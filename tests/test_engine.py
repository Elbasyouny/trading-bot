"""Tests for engine.py (the day-by-day trading loop) and backtest.py.

Run from the project folder:   .venv\\Scripts\\python -m pytest
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from backtest import run_backtest
from engine import Account, Costs, step_day
from risk import RiskGuard
from strategy import TrendMomentumStrategy
from tests.helpers import (CRYPTO, DAY, LIMITS, AlwaysBuy, RandomWeights,
                           assert_planned_within_limits, decide_once, demo_prices, run_engine)

NO_KILL = replace(LIMITS, max_drawdown_kill_pct=1.01)   # kill switch can't fire: keeps long tests trading
STRATEGIES = {"trend": TrendMomentumStrategy, "random": lambda: RandomWeights(seed=5)}


def backtest(opens, closes, strategy=None, limits=LIMITS, **kw):
    return run_backtest(opens, closes, strategy or TrendMomentumStrategy(), RiskGuard(limits, CRYPTO),
                        Costs(), CRYPTO, 1000.0, **kw)


# ----------------------------------------------------------------------------- no lookahead

class RecordingStrategy(TrendMomentumStrategy):
    """The real strategy, but it remembers the last date of every price history it is shown."""

    def __init__(self):
        super().__init__()
        self.seen: list[pd.Timestamp] = []

    def target_weights(self, closes_hist, llm_scores=None, held=None):
        self.seen.append(closes_hist.index[-1])
        return super().target_weights(closes_hist, llm_scores, held)


def scramble_after(opens, closes, k: int, seed: int = 1):
    """Copy of the prices with every day after day k multiplied by random nonsense."""
    rng = np.random.default_rng(seed)
    o, c = opens.copy(), closes.copy()
    o.iloc[k + 1:] = o.iloc[k + 1:].to_numpy() * rng.uniform(0.5, 1.5, o.iloc[k + 1:].shape)
    c.iloc[k + 1:] = c.iloc[k + 1:].to_numpy() * rng.uniform(0.5, 1.5, c.iloc[k + 1:].shape)
    return o, c


def test_strategy_never_sees_prices_after_the_decision_day():
    opens, closes = demo_prices()
    strat = RecordingStrategy()
    calls = [0]

    def after_day(i, date, *_):
        if len(strat.seen) > calls[0]:          # the strategy was asked for a decision today
            assert strat.seen[-1] == date, f"on {date.date()} it saw prices up to {strat.seen[-1].date()}"
            calls[0] = len(strat.seen)

    run_engine(opens, closes, strategy=strat, after_day=after_day)
    assert calls[0] > 50                       # it really made decisions


@pytest.mark.parametrize("k", [450, 700, 1000])
def test_changing_future_prices_does_not_change_the_past(k):
    """Replace every price after day k with nonsense: everything up to and including day k
    (cash, holdings, the orders decided on day k, account value) must be identical."""
    opens, closes = demo_prices()
    runs = []
    for o, c in [(opens, closes), scramble_after(opens, closes, k)]:
        snaps = []

        def after_day(i, date, acct, guard, equity, trades, prices):
            if i <= k:
                snaps.append((acct.cash, dict(acct.positions), [list(p) for p in acct.pending],
                              equity, guard.killed))

        run_engine(o, c, limits=NO_KILL, after_day=after_day)
        runs.append(snaps)
    assert runs[0] == runs[1]


def test_backtest_up_to_a_day_ignores_later_prices():
    opens, closes = demo_prices()
    k = 800
    a = backtest(opens, closes, limits=NO_KILL)
    b = backtest(*scramble_after(opens, closes, k), limits=NO_KILL)
    day_k = closes.index[k]
    pd.testing.assert_series_equal(a.equity[:day_k], b.equity[:day_k])
    ta = a.trades[a.trades["date"] <= day_k].reset_index(drop=True)
    tb = b.trades[b.trades["date"] <= day_k].reset_index(drop=True)
    pd.testing.assert_frame_equal(ta, tb)
    assert a.equity.iloc[-1] != b.equity.iloc[-1]      # sanity check: the scrambled future did matter


def test_orders_fill_at_the_next_days_open():
    opens, closes = demo_prices()
    costs = Costs()
    res = backtest(opens, closes, limits=NO_KILL)
    assert len(res.trades) > 20
    for t in res.trades.itertuples():
        slip = (costs.crypto_slippage_pct if t.symbol in CRYPTO else costs.stock_slippage_pct) / 100
        expected = opens.at[t.date, t.symbol] * (1 + slip if t.side == "BUY" else 1 - slip)
        assert t.price == pytest.approx(expected, rel=1e-12)
    assert res.trades["date"].min() > res.start_date   # decided at a close, filled the day after


# ----------------------------------------------------------------------------- cash never negative

@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("name", STRATEGIES)
def test_cash_never_goes_negative(seed, name):
    opens, closes = demo_prices(seed=seed, gap_scale=10)       # violent overnight jumps
    costs = Costs(stock_commission=1.0, stock_slippage_pct=0.5, crypto_fee_pct=0.5, crypto_slippage_pct=0.5)

    def after_day(i, date, acct, guard, equity, trades, prices):
        assert acct.cash >= 0, f"cash is {acct.cash!r} on {date.date()}"
        assert all(q >= 0 for q in acct.positions.values()), f"short position on {date.date()}"

    run_engine(opens, closes, strategy=STRATEGIES[name](), limits=NO_KILL, costs=costs,
               after_day=after_day)


def test_a_stock_order_pays_binances_minimum_fee_or_the_percentage_whichever_is_larger():
    binance = Costs(stock_commission=0.17, stock_fee_pct=0.05, stock_slippage_pct=0.0)
    assert binance.stock_fee(9.0) == pytest.approx(0.17)          # 0.05% of $9 is $0.0045: the minimum
    assert binance.stock_fee(1000.0) == pytest.approx(0.50)       # 0.05% of $1,000 is over the minimum
    assert binance.stock_fee(-9.0) == pytest.approx(0.17)         # sells pay it too
    for cash in (9.0, 50.0, 1000.0, 0.10):                        # the most a buy can be, fee included
        v = binance.stock_affordable(cash)
        assert v >= 0 and (v == 0 or v + binance.stock_fee(v) == pytest.approx(cash))
    assert Costs().stock_fee(9.0) == 0.0                          # defaults unchanged: no fee

    acct = Account(cash=9.0, pending=[["AAA", 1.0, 9.0]])         # $9 order with exactly $9 cash
    opens = pd.Series({"AAA": 9.0})
    _, trades = step_day(acct, RiskGuard(LIMITS, CRYPTO), AlwaysBuy(), binance, set(CRYPTO), DAY,
                         opens, pd.DataFrame([opens], index=[DAY]), opens, 5, 0.03, decide=False)
    assert trades[0]["fee"] == pytest.approx(0.17) and acct.cash == pytest.approx(0.0, abs=1e-9)
    assert acct.positions["AAA"] == pytest.approx(8.83 / 9.0)     # the fee came out of the $9


def test_buy_shrinks_when_the_price_jumps_overnight():
    """Orders decided at $10 and $10,000; overnight the prices double and triple."""
    acct = Account(cash=100.0, pending=[["AAA", 9.0, 10.0], ["BTCUSDT", 0.001, 10_000.0]])
    opens = pd.Series({"AAA": 20.0, "BTCUSDT": 30_000.0})
    closes = pd.DataFrame([opens], index=[DAY])
    _, trades = step_day(acct, RiskGuard(LIMITS, CRYPTO), AlwaysBuy(), Costs(), set(CRYPTO), DAY,
                         opens, closes, closes.iloc[-1], 5, 0.03, decide=False)
    assert acct.cash >= 0
    assert 0 < acct.positions["AAA"] < 9.0             # bought only what the cash allowed
    assert len(trades) == 2


# ----------------------------------------------------------------------------- limits after a rebalance

@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("name", STRATEGIES)
def test_limits_hold_after_every_rebalance(seed, name):
    opens, closes = demo_prices(seed=seed, gap_scale=5)
    checked = [0]

    def after_day(i, date, acct, guard, equity, trades, prices):
        if acct.days_since_rebalance == 0:                    # a rebalance was decided today
            assert_planned_within_limits(acct, guard, equity, prices, str(date.date()))
            checked[0] += 1

    run_engine(opens, closes, strategy=STRATEGIES[name](), limits=NO_KILL, after_day=after_day)
    assert checked[0] > 50


def test_rebalance_restores_cash_after_prices_drift_up():
    """Four stocks drifted up to 24.5% each, so cash is down to 2%. Each is only 0.75% above
    its 23.75% target, less than the 3% "skip small trades" threshold, but cash must get back to 5%."""
    acct, guard, equity = decide_once({s: 24.5 for s in ["AAA", "BBB", "CCC", "DDD"]}, 20.0,
                                      {s: 10.0 for s in ["AAA", "BBB", "CCC", "DDD"]})
    assert_planned_within_limits(acct, guard, equity, {s: 10.0 for s in "AAA BBB CCC DDD".split()})


def test_rebalance_keeps_crypto_under_its_cap_when_a_small_trim_is_skipped():
    """Targets: AAA 25%, BTC 10%, ETH 10%. BTC sits at 12% (a 2% trim, normally skipped) and
    ETH is bought from zero. Without care that ends at 22% crypto."""
    prices = {"AAA": 10.0, "BTCUSDT": 100.0, "ETHUSDT": 100.0}
    acct, guard, equity = decide_once({"AAA": 25.0, "BTCUSDT": 1.2}, 630.0, prices)
    assert_planned_within_limits(acct, guard, equity, prices)


def test_rebalance_trims_a_position_just_over_its_cap():
    """AAA is $3 over its 25% cap. A $3 sell is below the $5 minimum order, so sell at least $5."""
    prices = {"AAA": 10.0, "BBB": 10.0}
    acct, guard, equity = decide_once({"AAA": 25.3, "BBB": 25.0}, 497.0, prices)
    assert_planned_within_limits(acct, guard, equity, prices)


def test_rebalance_trims_crypto_that_drifted_over_its_cap():
    prices = {"AAA": 10.0, "BTCUSDT": 100.0, "ETHUSDT": 100.0}
    acct, guard, equity = decide_once({"AAA": 25.0, "BTCUSDT": 1.5, "ETHUSDT": 0.8}, 520.0, prices)
    assert_planned_within_limits(acct, guard, equity, prices)


# ----------------------------------------------------------------------------- kill switch

def test_kill_switch_sells_everything_and_stops():
    guard = RiskGuard(LIMITS, CRYPTO)
    acct = Account(cash=0.0, positions={"AAA": 50.0, "BTCUSDT": 0.03})   # BTC: a $3 leftover
    strat = AlwaysBuy()
    hist = []

    def day(n, aaa, btc, decide=True):
        date = DAY + pd.Timedelta(days=n)
        px = pd.Series({"AAA": aaa, "BTCUSDT": btc})
        hist.append(px.rename(date))
        closes = pd.DataFrame(hist)
        return step_day(acct, guard, strat, Costs(), set(CRYPTO), date, px, closes, px,
                        rebalance_every=1, min_trade_pct=0.03, decide=decide)

    day(0, 20.0, 100.0, decide=False)               # account worth $1,003: the peak
    day(1, 15.0, 100.0)                             # down 25%: kill switch
    assert guard.killed
    assert any(m.startswith("KILL SWITCH") for _, m in guard.events)
    assert {s for s, q, _ in acct.pending if q < 0} == {"AAA", "BTCUSDT"}   # sell orders for everything

    _, trades = day(2, 15.0, 100.0)                 # next open: everything is sold
    assert {t["symbol"] for t in trades if t["side"] == "SELL"} == {"AAA", "BTCUSDT"}
    assert all(q == 0 for q in acct.positions.values())
    cash_after = acct.cash

    for n in range(3, 30):                          # prices soar; the strategy still wants to buy
        _, trades = day(n, 15.0 * 1.05 ** n, 100.0 * 1.05 ** n)
        assert trades == [] and acct.pending == []
    assert acct.cash == cash_after
    assert all(q == 0 for q in acct.positions.values())


def test_kill_switch_in_a_full_backtest():
    """A 40% overnight crash on a fully invested account: everything is sold at the next
    open and the account stays in cash for the rest of the test, even though the strategy
    (AlwaysBuy) keeps asking to buy every day."""
    opens, closes = demo_prices()
    opens.iloc[600:] *= 0.6
    closes.iloc[600:] *= 0.6
    res = backtest(opens, closes, strategy=AlwaysBuy(), rebalance_every=1)
    kills = [d for d, m in res.risk_events if m.startswith("KILL SWITCH")]
    assert len(kills) == 1
    next_day = closes.index[closes.index.get_loc(kills[0]) + 1]
    after = res.trades[res.trades["date"] > kills[0]]
    assert len(after) > 0 and (after["side"] == "SELL").all()
    assert set(after["date"]) == {next_day}
    assert res.equity[res.equity.index > next_day].nunique() == 1    # only cash from then on
