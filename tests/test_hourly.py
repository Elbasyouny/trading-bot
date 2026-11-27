"""The hourly research simulator (research_hourly.py) on made-up prices: no downloads."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine import Costs
from research_hourly import simulate
from risk import RiskLimits

DAYS = pd.bdate_range("2025-01-01", periods=260)
WINDOW = DAYS[-60:]                                    # the days that have hour bars
HOURS = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
NO_COSTS = Costs(stock_commission=0.0, stock_slippage_pct=0.0, crypto_fee_pct=0.0, crypto_slippage_pct=0.0)


def daily_path(drops_at=(), drop=-0.03, n=len(DAYS)) -> np.ndarray:
    moves = np.full(n, 0.002)
    for i in drops_at:
        moves[i] = drop
    return 100 * np.cumprod(1 + moves)


def hour_bars(daily: dict[str, np.ndarray], intraday: dict | None = None):
    """Hour bars for the last 60 days: every bar of day d at that day's close (the move happens
    overnight), unless intraday[(symbol, day_index)] gives the 7 bar prices."""
    idx, rows = [], []
    for j, d in enumerate(WINDOW):
        di = len(DAYS) - len(WINDOW) + j
        for b, h in enumerate(HOURS):
            idx.append(pd.Timestamp(f"{d.date()} {h}"))
            rows.append({s: (intraday[(s, di)][b] if intraday and (s, di) in intraday else p[di])
                         for s, p in daily.items()})
    h = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
    closes = pd.DataFrame(daily, index=DAYS)
    for (s, di), bars in (intraday or {}).items():
        closes.loc[DAYS[di], s] = bars[-1]             # the official close = the last bar
    return h, h.copy(), closes


def run(mode, h_open, h_close, d_close, limits=RiskLimits(), first_bar=7 * 20):
    eligible = d_close.notna()
    return simulate(mode, h_open, h_close, d_close, eligible, NO_COSTS, limits, 1000.0, first_bar)


def sells_on(res, day) -> list[str]:
    t = res["trades"]
    if not len(t):
        return []
    t = t[(t["side"] == "SELL") & (pd.to_datetime(t["date"]).dt.normalize() == day)]
    return list(t["symbol"])


def test_checking_every_hour_sells_a_jump_the_same_day_the_daily_bot_misses_it():
    n = len(DAYS)
    d1, d2, jump = n - 5, n - 4, n - 3                 # two drops, then a day that jumps 10% and falls back
    a = daily_path(drops_at=(d1, d2))
    a[jump:] = a[d2]                                   # flat after the drops
    low = a[d2]
    intraday = {("A", jump): [low, low, low * 1.10, low * 1.10, low, low, low]}
    h_open, h_close, d_close = hour_bars({"A": a, "B": daily_path()}, intraday)
    hourly = run("daily-hourly", h_open, h_close, d_close)
    daily = run("daily", h_open, h_close, d_close)
    assert sells_on(hourly, DAYS[jump]) == ["A"]       # sold during the +10% hours
    t = hourly["trades"]
    sell = t[(t["side"] == "SELL")].iloc[0]
    assert abs(sell["price"] / low - 1.10) < 1e-9
    assert sells_on(daily, DAYS[jump]) == []           # the close was back down: the daily bot keeps waiting


def test_the_order_limit_counts_the_whole_day_not_each_decision():
    n = len(DAYS)
    stocks = {f"S{i}": daily_path(drops_at=(n - 6, n - 5), drop=-0.03 - 0.002 * i) for i in range(6)}
    h_open, h_close, d_close = hour_bars(stocks)
    res = run("daily-hourly", h_open, h_close, d_close, limits=RiskLimits(max_orders_per_day=2))
    per_day = pd.to_datetime(res["trades"]["date"]).dt.normalize().value_counts()
    assert per_day.max() <= 2 and res["capped_days"] > 0
    assert len(res["trades"]) >= 4                     # the rest waited for the next days


def test_no_decision_ever_uses_a_later_price():
    """Cut the prices after some hour: every trade up to that hour must stay exactly the same."""
    n = len(DAYS)
    stocks = {f"S{i}": daily_path(drops_at=(n - 9 + i, n - 8 + i), drop=-0.025 - 0.003 * i) for i in range(5)}
    stocks.update({f"U{i}": 100 * np.cumprod(np.full(n, 1.01)) for i in range(3)})   # steep uptrends: hourly dips
    rng = np.random.default_rng(3)
    intraday = {(s, n - 1 - k): list(p[n - 1 - k] * (1 + rng.normal(0, 0.01, 7)))   # bumpy hours: hourly dips
                for s, p in stocks.items() for k in range(len(WINDOW))}
    h_open, h_close, d_close = hour_bars(stocks, intraday)
    cut = h_close.index[-25]
    for mode, first in (("daily", 7 * 20), ("daily-hourly", 7 * 20), ("hourly", 201)):
        full = run(mode, h_open, h_close, d_close, first_bar=first)["trades"]
        short = run(mode, h_open.loc[:cut], h_close.loc[:cut], d_close.loc[:cut.normalize()], first_bar=first)["trades"]
        keep = lambda t: t[pd.to_datetime(t["date"]) <= cut].reset_index(drop=True)  # noqa: E731
        assert len(keep(full)) > 0, mode                                             # something to compare
        pd.testing.assert_frame_equal(keep(full), keep(short))
