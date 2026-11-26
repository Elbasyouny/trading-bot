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
            if o.value < lim.min_order_value:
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
