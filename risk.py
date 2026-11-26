"""The risk guard: hard rules that neither the strategy nor the AI can override.

Every order passes through here before it reaches the broker. Its job is to
stop bugs, bad data and model mistakes from doing damage, e.g. a typo that
tries to buy 100x too much, or a model that keeps buying into a crash.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Order:
    symbol: str
    qty: float          # positive = buy, negative = sell
    ref_price: float    # last known price, used for sizing checks

    @property
    def value(self) -> float:
        return abs(self.qty * self.ref_price)

    @property
    def is_buy(self) -> bool:
        return self.qty > 0


@dataclass
class RiskLimits:
    max_position_pct: float = 0.25       # most of your equity any one symbol can have
    max_crypto_pct: float = 0.20         # most of your equity all crypto together can have
    max_gross_exposure: float = 0.95     # always keep at least 5% cash, never borrow (no leverage)
    daily_loss_limit_pct: float = 0.03   # lose 3%+ in one day -> no new buys the next day
    max_drawdown_kill_pct: float = 0.20  # 20% below the peak -> sell everything and stop
    max_orders_per_day: int = 10
    max_order_value: float = 10_000.0    # "fat-finger" cap on any single order, in dollars
    min_order_value: float = 5.0         # ignore tiny orders that are mostly fees


class RiskGuard:
    def __init__(self, limits: RiskLimits, crypto_symbols: list[str]):
        self.limits = limits
        self.crypto = set(crypto_symbols)
        self.peak_equity: float | None = None
        self.prev_equity: float | None = None
        self.killed = False        # once True, stays True until a human restarts the bot
        self.buys_frozen = False
        self.events: list[tuple[pd.Timestamp, str]] = []

    def _log(self, date, msg: str) -> None:
        self.events.append((date, msg))

    def state(self) -> dict:
        """What must be saved between paper-trading runs."""
        return {"peak_equity": self.peak_equity, "prev_equity": self.prev_equity,
                "killed": self.killed,
                "events": [[str(pd.Timestamp(d).date()), m] for d, m in self.events[-200:]]}

    def load_state(self, s: dict) -> None:
        self.peak_equity = s.get("peak_equity")
        self.prev_equity = s.get("prev_equity")
        self.killed = s.get("killed", False)
        self.events = [(pd.Timestamp(d), m) for d, m in s.get("events", [])]

    def update_equity(self, date, equity: float) -> None:
        """Call once per day with the account value at the close."""
        lim = self.limits
        self.peak_equity = equity if self.peak_equity is None else max(self.peak_equity, equity)
        drawdown = 1 - equity / self.peak_equity
        if not self.killed and drawdown >= lim.max_drawdown_kill_pct:
            self.killed = True
            self._log(date, f"KILL SWITCH: {drawdown:.1%} below peak. Selling everything, trading stopped.")

        self.buys_frozen = False
        if self.prev_equity:
            day_return = equity / self.prev_equity - 1
            if day_return <= -lim.daily_loss_limit_pct:
                self.buys_frozen = True
                self._log(date, f"Daily loss {day_return:.1%}: buys frozen for the next session.")
        self.prev_equity = equity

    def clamp_weights(self, weights: pd.Series) -> pd.Series:
        """Trim the strategy's target weights to fit the limits."""
        lim = self.limits
        w = weights.fillna(0.0).clip(lower=0.0)          # no short selling
        w = w.clip(upper=lim.max_position_pct)
        crypto_cols = [s for s in w.index if s in self.crypto]
        crypto_total = w[crypto_cols].sum()
        if crypto_total > lim.max_crypto_pct:
            w[crypto_cols] *= lim.max_crypto_pct / crypto_total
        gross = w.sum()
        if gross > lim.max_gross_exposure:
            w *= lim.max_gross_exposure / gross
        return w

    def _too_small(self, o: Order) -> bool:
        # (1 - 1e-9): a $5 order that floating-point math computes as $4.9999999999 still counts as $5.
        return o.value < self.limits.min_order_value * (1 - 1e-9)

    def filter_orders(self, date, orders: list[Order]) -> list[Order]:
        """Drop or shrink orders that break a rule. Sells always go first."""
        lim = self.limits
        approved: list[Order] = []
        for o in orders:
            if not np.isfinite(o.ref_price) or o.ref_price <= 0 or not np.isfinite(o.qty):
                self._log(date, f"Rejected {o.symbol}: bad price or quantity.")
                continue
            if self.killed and o.is_buy:
                continue
            if self.buys_frozen and o.is_buy:
                self._log(date, f"Skipped buy of {o.symbol}: buys frozen after a big daily loss.")
                continue
            liquidating = self.killed and not o.is_buy   # kill switch: sell EVERYTHING, even tiny leftovers
            if self._too_small(o) and not liquidating:
                continue
            if o.value > lim.max_order_value:
                scale = lim.max_order_value / o.value
                self._log(date, f"Shrunk {o.symbol} order from ${o.value:,.0f} to ${lim.max_order_value:,.0f}.")
                o = Order(o.symbol, o.qty * scale, o.ref_price)
            approved.append(o)

        approved.sort(key=lambda o: o.qty)  # sells (negative) first, to free up cash
        if len(approved) > lim.max_orders_per_day:
            self._log(date, f"Too many orders ({len(approved)}); kept the first {lim.max_orders_per_day}.")
            approved = approved[: lim.max_orders_per_day]
        return approved

    def fit_to_limits(self, date, orders: list[Order], holdings: dict, prices, equity: float) -> list[Order]:
        """Last check on a rebalance: makes the account the orders will leave behind obey the
        limits, valued at the prices the decision was made with:
          - no symbol is worth more than max_position_pct of the account,
          - all crypto together is at most max_crypto_pct,
          - everything held together is at most max_gross_exposure (the rest stays cash).
        First it sells more where needed (largest holdings first), then it shrinks buys.
        `holdings` is what each symbol is worth right now; `prices` is what it was valued at.
        Only limitation: a holding worth less than min_order_value can't be sold (the broker refuses)."""
        lim = self.limits
        # Sells below the minimum order size will be refused, so plan as if they don't happen.
        sell_orders = {o.symbol: o for o in orders if not o.is_buy and not self._too_small(o)}
        buys = [o for o in orders if o.is_buy]
        after_sells = dict(holdings)
        for o in sell_orders.values():
            after_sells[o.symbol] = after_sells.get(o.symbol, 0.0) + o.qty * o.ref_price

        def sell_more(symbols: list[str], excess: float, what: str) -> None:
            if any(after_sells[s] >= lim.min_order_value for s in symbols):
                self._log(date, f"Selling an extra ${max(excess, lim.min_order_value):,.0f} so {what} "
                                f"stays within its limit.")
            for s in sorted(symbols, key=lambda s: after_sells[s], reverse=True):
                if excess <= 1e-9:
                    break
                if after_sells[s] < lim.min_order_value:          # too small to sell
                    continue
                amount = min(max(excess, lim.min_order_value), after_sells[s])
                old_qty = sell_orders[s].qty if s in sell_orders else 0.0
                sell_orders[s] = Order(s, old_qty - amount / prices[s], prices[s])
                after_sells[s] -= amount
                excess -= amount

        # 1. Sell side: fix anything the planned sells leave over a limit.
        for s in list(after_sells):
            excess = after_sells[s] - lim.max_position_pct * equity
            if excess > 1e-9 * equity:
                sell_more([s], excess, s)
        crypto_held = [s for s in after_sells if s in self.crypto]
        excess = sum(after_sells[s] for s in crypto_held) - lim.max_crypto_pct * equity
        if excess > 1e-9 * equity:
            sell_more(crypto_held, excess, "crypto")
        excess = sum(after_sells.values()) - lim.max_gross_exposure * equity
        if excess > 1e-9 * equity:
            sell_more(list(after_sells), excess, "the total invested")
        sells = list(sell_orders.values())
        if not buys:
            return sells

        # 2. Buy side. Each symbol: a buy can only fill the room left under max_position_pct.
        vals = [min(o.value, max(lim.max_position_pct * equity - after_sells.get(o.symbol, 0.0), 0.0))
                for o in buys]
        # 3. All crypto together: shrink the crypto buys by the same fraction.
        crypto_room = lim.max_crypto_pct * equity - sum(v for s, v in after_sells.items() if s in self.crypto)
        idx = [i for i, o in enumerate(buys) if o.symbol in self.crypto]
        crypto_buys = sum(vals[i] for i in idx)
        if crypto_buys > 0 and crypto_buys > crypto_room:
            for i in idx:
                vals[i] *= max(crypto_room, 0.0) / crypto_buys
        # 4. Everything together: shrink all buys by the same fraction.
        room = lim.max_gross_exposure * equity - sum(after_sells.values())
        total = sum(vals)
        if total > 0 and total > room:
            vals = [v * max(room, 0.0) / total for v in vals]

        cut = sum(o.value for o in buys) - sum(vals)
        if cut >= lim.min_order_value:
            self._log(date, f"Buys cut by ${cut:,.0f} to stay within the position, crypto and cash limits.")
        kept = [Order(o.symbol, v / o.ref_price, o.ref_price) for o, v in zip(buys, vals)
                if v >= lim.min_order_value]
        return sells + kept
