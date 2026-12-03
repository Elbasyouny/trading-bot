"""The trading engine: processes ONE trading day at a time.

The backtest (years of history) and the paper trader (one new day per run,
with a saved fake account) both use this exact code, so the paper account
behaves exactly like the backtest did.

Each day:
  1. Fill the orders decided yesterday at today's open (sells first).
  2. Value the account at today's close; the risk guard checks it.
  3. If it's a rebalance day, decide tomorrow's orders.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from risk import Order, RiskGuard
from strategy import TrendMomentumStrategy


@dataclass
class Costs:
    stock_commission: float = 0.0      # minimum fee in dollars per stock order
    stock_slippage_pct: float = 0.10   # you buy a bit above / sell a bit below the quoted price
    crypto_fee_pct: float = 0.10       # percent of order value
    crypto_slippage_pct: float = 0.05
    stock_fee_pct: float = 0.0         # percent of order value; a stock order pays this or the minimum, the larger

    def stock_fee(self, value: float) -> float:
        """Fee for a stock order worth `value` dollars: the percentage, but at least the minimum."""
        return max(self.stock_commission, abs(value) * self.stock_fee_pct / 100)

    def stock_affordable(self, cash: float) -> float:
        """Most a stock buy can be worth so that it and its fee fit in `cash`."""
        return max(min(cash - self.stock_commission, cash / (1 + self.stock_fee_pct / 100)), 0.0)


@dataclass
class Account:
    """A (fake or simulated) brokerage account. Saved to JSON between paper-trading runs."""
    cash: float
    positions: dict = field(default_factory=dict)      # symbol -> quantity held
    pending: list = field(default_factory=list)        # [symbol, qty, ref_price] to fill at next open
    days_since_rebalance: int = 1_000_000              # large = rebalance at the first chance
    last_date: str | None = None                       # last trading day processed
    total_fees: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Account":
        return cls(**d)

    def equity(self, prices: pd.Series) -> float:
        held = 0.0
        for sym, qty in self.positions.items():
            px = prices.get(sym, np.nan)
            if qty and np.isfinite(px):
                held += qty * px
        return self.cash + held


def _fill_pending(acct: Account, guard: RiskGuard, costs: Costs, crypto: set, date, open_row: pd.Series) -> list[dict]:
    trades = []
    for sym, qty, _ref in sorted(acct.pending, key=lambda o: o[1]):   # sells (negative) first
        px = open_row.get(sym, np.nan)
        if not np.isfinite(px) or px <= 0:
            continue
        is_c = sym in crypto
        slip = (costs.crypto_slippage_pct if is_c else costs.stock_slippage_pct) / 100
        fill = px * (1 + slip) if qty > 0 else px * (1 - slip)
        held = acct.positions.get(sym, 0.0)
        if qty < 0:
            qty = max(qty, -held)                                # can't sell what we don't own

        def fee_for(q: float) -> float:
            return abs(q * fill) * costs.crypto_fee_pct / 100 if is_c else costs.stock_fee(q * fill)

        if qty > 0 and qty * fill + fee_for(qty) > acct.cash:    # not enough cash: buy less
            if is_c:
                qty = acct.cash / (fill * (1 + costs.crypto_fee_pct / 100))
            else:
                qty = costs.stock_affordable(acct.cash) / fill
        liquidating = guard.killed and qty < 0                   # kill switch: sell even tiny leftovers
        if qty == 0 or (abs(qty * fill) < guard.limits.min_order_value and not liquidating):
            continue
        fee = fee_for(qty)
        acct.cash -= qty * fill + fee
        if -1e-9 < acct.cash < 0:                                # rounding error (about 1e-15), not real debt
            acct.cash = 0.0
        acct.positions[sym] = held + qty
        if abs(acct.positions[sym]) < 1e-12:
            acct.positions[sym] = 0.0
        acct.total_fees += fee
        trades.append({"date": pd.Timestamp(date), "symbol": sym, "side": "BUY" if qty > 0 else "SELL",
                       "qty": abs(qty), "price": fill, "value": abs(qty * fill), "fee": fee})
    acct.pending = []
    return trades


def _decide_orders(acct: Account, guard: RiskGuard, strategy: TrendMomentumStrategy, crypto: set,
                   date, closes_hist: pd.DataFrame, px_now: pd.Series, equity: float,
                   min_trade_pct: float, llm_row: pd.Series | None) -> list[Order]:
    lim = guard.limits
    holdings = {s: q * px_now[s] for s, q in acct.positions.items()          # what each holding is worth now
                if q > 0 and np.isfinite(px_now.get(s, np.nan))}
    held = {s: v / equity for s, v in holdings.items()} if equity > 0 else {}
    target_w = guard.clamp_weights(strategy.target_weights(closes_hist, llm_row, held=held))
    crypto_val = sum(v for s, v in holdings.items() if s in crypto)
    crypto_over = crypto_val > lim.max_crypto_pct * equity
    # Prices drift up between rebalances. If everything held is now worth more than
    # max_gross_exposure (cash under 5%), trim every position that is above its target.
    over_exposed = sum(holdings.values()) > lim.max_gross_exposure * equity

    orders = []
    symbols = list(dict.fromkeys(list(closes_hist.columns) + list(acct.positions)))
    for s in symbols:
        price = px_now.get(s, np.nan)
        if not np.isfinite(price) or price <= 0:
            continue
        held = acct.positions.get(s, 0.0)
        w = float(target_w.get(s, 0.0))      # symbols removed from the config get weight 0 (sold)
        current_val = held * price
        target_val = w * equity
        diff = target_val - current_val
        opening_or_closing = (held == 0 and target_val > 0) or (w == 0 and held > 0)
        # Prices drift between rebalances; anything now over a risk limit must be trimmed.
        over_limit = (current_val > lim.max_position_pct * equity or (s in crypto and crypto_over)
                      or (over_exposed and diff < 0))
        # Skip small top-ups/trims: they mostly pay fees. Always allow entries, exits and limit fixes.
        if not (opening_or_closing or over_limit) and abs(diff) < min_trade_pct * equity:
            continue
        if w == 0 and held > 0:
            orders.append(Order(s, -held, price))
        elif over_limit and diff < 0:
            # A limit is broken: sell at least one minimum-size order, even if the overshoot is smaller.
            sell_val = min(max(-diff, lim.min_order_value), current_val)
            orders.append(Order(s, -sell_val / price, price))
        elif abs(diff) >= lim.min_order_value:
            orders.append(Order(s, diff / price, price))
    # Skipped small trims and unsellable leftovers can still break a limit: the guard checks the
    # account these orders will leave behind and fixes it, then applies its per-order rules.
    return guard.filter_orders(date, guard.fit_to_limits(date, orders, holdings, px_now, equity))


decide_orders = _decide_orders   # public name: live_trade.py uses the same rebalance decision


def step_day(acct: Account, guard: RiskGuard, strategy: TrendMomentumStrategy, costs: Costs,
             crypto: set, date, open_row: pd.Series, closes_hist: pd.DataFrame, value_row: pd.Series,
             rebalance_every: int, min_trade_pct: float, llm_row: pd.Series | None = None,
             decide: bool = True) -> tuple[float, list[dict]]:
    """Process one trading day. Returns (equity at close, trades filled today)."""
    trades = _fill_pending(acct, guard, costs, crypto, date, open_row)

    equity = acct.equity(value_row)
    guard.update_equity(date, equity)
    acct.last_date = str(pd.Timestamp(date).date())
    acct.days_since_rebalance += 1

    if not decide:
        return equity, trades

    if guard.killed:
        sells = [Order(s, -q, value_row.get(s, np.nan)) for s, q in acct.positions.items() if q > 0]
        acct.pending = [[o.symbol, o.qty, o.ref_price] for o in guard.filter_orders(date, sells)]
    elif len(closes_hist) >= strategy.warmup() and acct.days_since_rebalance >= rebalance_every:
        orders = _decide_orders(acct, guard, strategy, crypto, date, closes_hist, value_row,
                                equity, min_trade_pct, llm_row)
        acct.pending = [[o.symbol, o.qty, o.ref_price] for o in orders]
        acct.days_since_rebalance = 0
    return equity, trades
