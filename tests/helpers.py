"""Shared helpers for the tests: fake prices, test strategies and a day-by-day engine runner."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import make_demo_prices
from engine import Account, Costs, step_day
from risk import RiskGuard, RiskLimits
from strategy import TrendMomentumStrategy

STOCKS = ["AAA", "BBB", "CCC", "DDD", "EEE"]
CRYPTO = ["BTCUSDT", "ETHUSDT"]
LIMITS = RiskLimits()      # the defaults are the same numbers as config.yaml
EPS = 1e-9                 # allowance for floating-point rounding only, nothing more
DAY = pd.Timestamp("2024-01-02")


def demo_prices(seed: int = 7, gap_scale: float = 1.0, end: str = "2019-12-31"):
    """Fake daily prices (opens, closes). gap_scale > 1 makes the jump from yesterday's close to
    today's open bigger, which stresses the "decide at the close, fill at the next open" logic."""
    opens, closes = make_demo_prices(STOCKS, CRYPTO, start="2015-01-01", end=end, seed=seed)
    if gap_scale != 1.0:
        gap = np.log(opens / closes.shift(1))
        opens = (closes.shift(1) * np.exp(gap * gap_scale)).fillna(opens)
    return opens, closes


class AlwaysBuy(TrendMomentumStrategy):
    """Test strategy: always wants an equal share of every symbol, from day one."""

    def warmup(self) -> int:
        return 1

    def target_weights(self, closes_hist, llm_scores=None, held=None):
        cols = closes_hist.columns
        return pd.Series(1.0 / len(cols), index=cols)


class RandomWeights(TrendMomentumStrategy):
    """Test strategy: random target weights that often add up to far more than 100%,
    so the risk guard has to work hard on every rebalance."""

    def __init__(self, seed: int = 0):
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def warmup(self) -> int:
        return 1

    def target_weights(self, closes_hist, llm_scores=None, held=None):
        w = self.rng.dirichlet(np.ones(closes_hist.shape[1])) * self.rng.uniform(0.3, 2.0)
        return pd.Series(w, index=closes_hist.columns)


def run_engine(opens, closes, strategy=None, limits=LIMITS, costs=None, cash=1000.0,
               rebalance_every=5, min_trade_pct=0.03, after_day=None):
    """The same loop as backtest.run_backtest, but calls
    after_day(i, date, acct, guard, equity, trades, prices) at the end of every day."""
    strategy = strategy or TrendMomentumStrategy()
    costs = costs or Costs()
    guard = RiskGuard(limits, CRYPTO)
    acct = Account(cash=cash)
    value_px = closes.ffill()
    for i, date in enumerate(closes.index):
        equity, trades = step_day(acct, guard, strategy, costs, set(CRYPTO), date, opens.iloc[i],
                                  closes.iloc[: i + 1], value_px.iloc[i], rebalance_every,
                                  min_trade_pct)
        if after_day:
            after_day(i, date, acct, guard, equity, trades, value_px.iloc[i])
    return acct, guard


def decide_once(positions: dict, cash: float, prices: dict, strategy=None, limits=LIMITS):
    """Run a single decision day on a hand-made account. Returns (account, guard, equity)."""
    guard = RiskGuard(limits, CRYPTO)
    acct = Account(cash=cash, positions=dict(positions))
    px = pd.Series(prices, dtype=float)
    closes = pd.DataFrame([px], index=[DAY])
    equity, _ = step_day(acct, guard, strategy or AlwaysBuy(), Costs(), set(CRYPTO), DAY, px,
                         closes, px, rebalance_every=1, min_trade_pct=0.03)
    return acct, guard, equity


def planned_quantities(acct) -> dict:
    """What the account will hold once the orders waiting in acct.pending have filled."""
    qty = dict(acct.positions)
    for sym, q, _ref in acct.pending:
        qty[sym] = qty.get(sym, 0.0) + q
    return qty


def assert_planned_within_limits(acct, guard, equity: float, prices, label: str = "") -> None:
    """The hard limits, checked on the account as it will be after today's rebalance orders,
    valued at the prices the decision was made with (yesterday's close for tomorrow's fill)."""
    lim = guard.limits
    qty = planned_quantities(acct)
    vals = {s: q * prices[s] for s, q in qty.items()}
    for s, q in qty.items():
        assert q >= -EPS, f"{label}: short position in {s}"
        assert vals[s] <= lim.max_position_pct * equity * (1 + EPS), \
            f"{label}: {s} would be {vals[s] / equity:.2%} of the account"
    crypto = sum(v for s, v in vals.items() if s in CRYPTO)
    assert crypto <= lim.max_crypto_pct * equity * (1 + EPS), \
        f"{label}: crypto would be {crypto / equity:.2%} of the account"
    total = sum(vals.values())
    assert total <= lim.max_gross_exposure * equity * (1 + EPS), \
        f"{label}: {total / equity:.2%} invested, so cash would be under 5%"
