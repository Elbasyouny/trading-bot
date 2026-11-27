"""The daily dip-buying strategy: buy a sharp drop in an uptrend, sell on the bounce."""
import numpy as np
import pandas as pd

from backtest import Costs, run_backtest
from risk import RiskGuard, RiskLimits
from strategy import DipBuyStrategy, rsi

DAYS = pd.bdate_range("2020-01-01", periods=260)


def uptrend_then(last_moves: list[float], start: float = 100.0) -> pd.Series:
    """Rises 0.2% a day, then the given daily moves at the end (e.g. [-0.03, -0.03] = two 3% drops)."""
    n = len(DAYS) - len(last_moves)
    moves = [0.002] * n + last_moves
    return pd.Series(start * np.cumprod([1 + m for m in moves]), index=DAYS)


def downtrend_then(last_moves: list[float]) -> pd.Series:
    n = len(DAYS) - len(last_moves)
    moves = [-0.002] * n + last_moves
    return pd.Series(100 * np.cumprod([1 + m for m in moves]), index=DAYS)


def test_rsi_is_low_after_drops_and_high_after_rises():
    closes = pd.DataFrame({"DOWN": uptrend_then([-0.03, -0.03]), "UP": uptrend_then([0.01, 0.01])})
    r = rsi(closes.iloc[-60:], 2)
    assert r["DOWN"] < 10
    assert r["UP"] > 90


def test_buys_a_sharp_dip_in_an_uptrend_but_not_in_a_downtrend():
    closes = pd.DataFrame({"DIP": uptrend_then([-0.03, -0.03]), "FALLING": downtrend_then([-0.03, -0.03]),
                           "CALM": uptrend_then([])})
    w = DipBuyStrategy().target_weights(closes)
    assert w["DIP"] == 0.18                       # 90% split into 5 slots
    assert w["FALLING"] == 0 and w["CALM"] == 0


def test_holds_until_the_bounce_then_sells():
    still_down = pd.DataFrame({"A": uptrend_then([-0.03, -0.03, -0.01])})
    bounced = pd.DataFrame({"A": uptrend_then([-0.03, -0.03, 0.05])})
    s = DipBuyStrategy()
    assert s.target_weights(still_down, held={"A": 0.15})["A"] == 0.15    # keeps its size: no topping up
    assert s.target_weights(bounced, held={"A": 0.20})["A"] == 0          # back above its 5-day average


def test_more_dips_than_slots_buys_the_most_oversold_first():
    closes = pd.DataFrame({f"S{i}": uptrend_then([-0.02 - 0.005 * i, -0.02 - 0.005 * i]) for i in range(7)})
    w = DipBuyStrategy(slots=5).target_weights(closes)
    assert sorted(w[w > 0].index) == ["S2", "S3", "S4", "S5", "S6"]      # the five biggest drops


def test_held_positions_use_up_slots_and_room():
    closes = pd.DataFrame({"OLD": uptrend_then([-0.03, -0.03]), "NEW1": uptrend_then([-0.04, -0.04]),
                           "NEW2": uptrend_then([-0.05, -0.05])})
    w = DipBuyStrategy(slots=2).target_weights(closes, held={"OLD": 0.45})
    assert w["OLD"] == 0.45
    assert (w[["NEW1", "NEW2"]] > 0).sum() == 1   # only one free slot left
    assert w["NEW2"] == 0.45                      # the deeper dip wins it


def test_eligible_list_blocks_buys_but_not_exits():
    closes = pd.DataFrame({"A": uptrend_then([-0.03, -0.03]), "B": uptrend_then([-0.03, -0.03])})
    eligible = pd.DataFrame(True, index=DAYS, columns=["A", "B"])
    eligible["B"] = False
    w = DipBuyStrategy(eligible=eligible).target_weights(closes)
    assert w["A"] > 0 and w["B"] == 0
    still_down = pd.DataFrame({"B": uptrend_then([-0.03, -0.03, -0.01])})
    assert DipBuyStrategy(eligible=eligible[["B"]]).target_weights(still_down, held={"B": 0.1})["B"] == 0.1


def test_llama_can_veto_a_dip_buy():
    closes = pd.DataFrame({"A": uptrend_then([-0.03, -0.03]), "B": uptrend_then([-0.03, -0.03])})
    w = DipBuyStrategy(llm_weight=0.3).target_weights(closes, pd.Series({"A": -0.9, "B": 0.2}))
    assert w["A"] == 0 and w["B"] > 0


def test_daily_backtest_trades_often_and_stays_inside_the_limits():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2018-01-01", periods=900)
    syms = [f"S{i}" for i in range(8)] + ["BTCUSDT"]
    rets = rng.normal(0.0006, 0.02, size=(len(days), len(syms)))
    closes = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=days, columns=syms)
    opens = closes.shift(1).fillna(closes.iloc[0]) * (1 + rng.normal(0, 0.003, closes.shape))
    limits = RiskLimits()
    guard = RiskGuard(limits, ["BTCUSDT"])
    res = run_backtest(opens, closes, DipBuyStrategy(), guard, Costs(), ["BTCUSDT"], 1000.0,
                       rebalance_every=1, min_trade_pct=0.03)
    t = res.trades
    assert len(t) > 100                                         # it really trades most weeks
    assert (t["value"] >= limits.min_order_value - 1e-9).all() or guard.killed
    per_day = t.groupby("date").size()
    assert per_day.max() <= limits.max_orders_per_day
