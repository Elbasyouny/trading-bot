"""Backtest: replays history day by day through the same engine the paper trader uses.

No peeking at the future: decisions use prices up to day T's close,
and the orders fill at day T+1's open (with slippage and fees).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine import Account, Costs, step_day
from risk import RiskGuard
from strategy import TrendMomentumStrategy

__all__ = ["Costs", "BacktestResult", "run_backtest", "performance"]


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    risk_events: list
    total_fees: float
    start_date: pd.Timestamp


def run_backtest(opens: pd.DataFrame, closes: pd.DataFrame, strategy: TrendMomentumStrategy,
                 guard: RiskGuard, costs: Costs, crypto_symbols: list[str], start_cash: float,
                 rebalance_every: int = 5, min_trade_pct: float = 0.03,
                 llm_scores: pd.DataFrame | None = None) -> BacktestResult:
    crypto = set(crypto_symbols)
    value_px = closes.ffill()
    acct = Account(cash=float(start_cash))
    equity_points, trades = [], []
    n = len(closes)

    for i, date in enumerate(closes.index):
        llm_row = None
        if llm_scores is not None and date in llm_scores.index:
            llm_row = llm_scores.loc[date]
        equity, filled = step_day(acct, guard, strategy, costs, crypto, date, opens.iloc[i],
                                  closes.iloc[: i + 1], value_px.iloc[i], rebalance_every,
                                  min_trade_pct, llm_row, decide=(i < n - 1))
        equity_points.append((date, equity))
        trades.extend(filled)

    return BacktestResult(
        equity=pd.Series(dict(equity_points), name="equity"),
        trades=pd.DataFrame(trades),
        risk_events=guard.events,
        total_fees=acct.total_fees,
        start_date=closes.index[min(strategy.warmup() - 1, n - 1)],
    )


def performance(equity: pd.Series) -> dict:
    """Standard scorecard for an equity curve."""
    equity = equity.dropna()
    if len(equity) < 2:
        return {}
    rets = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    total = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else float("nan")
    vol = rets.std() * np.sqrt(252)
    sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else float("nan")
    max_dd = (equity / equity.cummax() - 1).min()
    return {
        "Total return": total,
        "CAGR (compound annual growth rate)": cagr,
        "Volatility (annualized)": vol,
        "Sharpe ratio (return per unit of risk)": sharpe,
        "Max drawdown (worst drop from a peak)": max_dd,
    }
