"""The trade-picker AI: no peeking at the future, honest labels, and fee-aware trading.
Made-up prices only: no internet and no real model training needed (except one tiny fit)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine import Costs
from picker import (FEATURES, PickerStrategy, SpyParkedPicker, calibrate, calm, excess_return, feature_frames, fit,
                    forward_return, predict, risk_units, round_trip_hurdle, to_rows, train_rows_before)

BINANCE = Costs(stock_commission=0.17, stock_fee_pct=0.05, stock_slippage_pct=0.10)


def prices(n=320, syms=("AAA", "BBB", "CCC", "DDD"), seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n)
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, len(syms))), axis=0)),
                          index=days, columns=list(syms))
    opens = closes.shift(1).fillna(closes.iloc[0]) * (1 + rng.normal(0, 0.005, (n, len(syms))))
    volumes = pd.DataFrame(rng.integers(1e5, 1e6, (n, len(syms))).astype(float), index=days, columns=list(syms))
    spy = pd.Series(300 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=days)
    return opens, closes, volumes, spy


def test_a_days_features_use_only_prices_up_to_that_close():
    opens, closes, volumes, spy = prices()
    before = feature_frames(opens, closes, closes, volumes, spy)
    cut = closes.index[280]
    later = closes.index > cut
    o2, c2, v2, s2 = opens.copy(), closes.copy(), volumes.copy(), spy.copy()
    c2[later] *= 3.0                                     # rewrite the future completely
    o2[later] *= 0.2
    v2[later] *= 50
    s2[later] *= 0.5
    after = feature_frames(o2, c2, c2, v2, s2)
    assert list(before) == FEATURES
    for name in FEATURES:
        pd.testing.assert_frame_equal(before[name].loc[:cut], after[name].loc[:cut], check_names=False,
                                      obj=name)
    assert before["r250"].loc[cut].notna().all()         # long features exist once there's enough history


def test_the_label_is_bought_at_the_next_open_and_sold_horizon_days_later():
    opens = pd.DataFrame({"AAA": np.arange(1.0, 21.0)}, index=pd.bdate_range("2020-01-01", periods=20))
    y = forward_return(opens, 3)["AAA"]
    assert y.iloc[0] == pytest.approx(opens["AAA"].iloc[4] / opens["AAA"].iloc[1] - 1)
    assert y.iloc[-4:].isna().all()                      # the last days have no known outcome yet


def test_training_only_uses_labels_that_ended_before_the_test_year():
    cal = pd.bdate_range("2017-06-01", "2018-03-01")
    start, h = pd.Timestamp("2018-01-01"), 5
    ok = train_rows_before(cal, cal, start, h)
    first = cal.searchsorted(start)
    for i in np.flatnonzero(ok):
        assert cal[i + 1 + h] < start                    # sold before the first test day
    assert ok[first - (h + 2)] and not ok[first - (h + 1)]
    assert not ok[first:].any()


def test_the_round_trip_hurdle_is_two_fees_plus_slippage():
    assert round_trip_hurdle(BINANCE, 45.0) == pytest.approx(2 * 0.17 / 45 + 0.002)     # about 0.96%
    assert round_trip_hurdle(BINANCE, 9.0) == pytest.approx(2 * 0.17 / 9 + 0.002)       # about 3.98%


def run_days(strat, preds, held_after_buy=True):
    """Call the strategy day by day like the engine does, filling every buy and sell."""
    held, log = {}, []
    for i, day in enumerate(preds.index):
        w = strat.target_weights(pd.DataFrame(index=preds.index[: i + 1], columns=preds.columns), held=held)
        held = {s: v for s, v in w.items() if v > 0} if held_after_buy else {}
        log.append(sorted(held))
    return log


def test_it_buys_only_what_beats_the_fee_and_holds_for_the_horizon():
    days = pd.bdate_range("2021-01-04", periods=12)
    preds = pd.DataFrame({"LOW": 0.005, "HIGH": 0.03, "NEG": -0.02}, index=days)   # predicted gains
    strat = PickerStrategy(preds, horizon=5, slots=2, costs=BINANCE, account_dollars=50)
    assert strat.hurdle == pytest.approx(round_trip_hurdle(BINANCE, 22.5))         # 2 slots of $22.50
    log = run_days(strat, preds)
    assert log[0] == ["HIGH"]                                # +0.5% doesn't pay a 1.7% round trip
    assert all(day == ["HIGH"] for day in log)               # still predicted to rise: kept, no new fees

    preds.loc[days[5]:, "HIGH"] = -0.01                       # from day 5 on the model turns negative
    strat = PickerStrategy(preds, horizon=5, slots=2, costs=BINANCE, account_dollars=50)
    log = run_days(strat, preds)
    assert log[4] == ["HIGH"]                                 # held for the full 5 days
    assert log[5] == []                                       # then sold, and nothing else is worth buying


def test_a_buy_that_did_not_fill_is_forgotten_and_never_exceeds_the_slots():
    days = pd.bdate_range("2021-01-04", periods=4)
    preds = pd.DataFrame({"A": 0.05, "B": 0.04, "C": 0.03}, index=days)
    strat = PickerStrategy(preds, horizon=5, slots=2, costs=BINANCE, account_dollars=50)
    w = strat.target_weights(pd.DataFrame(index=days[:1], columns=preds.columns), held={})
    assert sorted(w[w > 0].index) == ["A", "B"] and w.sum() == pytest.approx(0.90)
    strat.target_weights(pd.DataFrame(index=days[:2], columns=preds.columns), held={})   # nothing filled
    assert strat.entry == {"A": 1, "B": 1}                    # re-picked today, old entries dropped


def test_the_model_learns_a_planted_pattern_and_ignores_the_future():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(6000, len(FEATURES))), columns=FEATURES)
    y = pd.Series(0.02 * X["rsi2"] - 0.01 * X["r5"] + rng.normal(0, 0.01, len(X)))   # a real, learnable signal
    model = fit(X.iloc[:5000], y.iloc[:5000])
    p = predict(model, X.iloc[5000:])
    assert np.corrcoef(p, y.iloc[5000:])[0, 1] > 0.6


def test_only_calm_stocks_of_5_dollars_or_more_can_be_picked():
    raw = pd.DataFrame({"OK": [20.0], "CHEAP": [4.0], "WILD": [20.0], "EDGE": [5.0]})
    vol = pd.DataFrame({"OK": [0.015], "CHEAP": [0.015], "WILD": [0.06], "EDGE": [0.03]})
    assert calm(raw, vol).iloc[0].to_dict() == {"OK": True, "CHEAP": False, "WILD": False, "EDGE": True}


def test_the_risk_aware_label_is_the_gain_over_spy_in_units_of_the_stocks_typical_move():
    days = pd.bdate_range("2020-01-01", periods=10)
    opens = pd.DataFrame({"AAA": np.linspace(100, 109, 10)}, index=days)
    spy = pd.Series(np.linspace(300, 303, 10), index=days)
    ex = excess_return(opens, spy, 3)["AAA"]
    a, s = opens["AAA"], spy                                   # bought at day 1's open, sold at day 4's
    assert ex.iloc[0] == pytest.approx((a.iloc[4] / a.iloc[1] - 1) - (s.iloc[4] / s.iloc[1] - 1))
    units = risk_units(pd.DataFrame({"AAA": [0.02] * 10}, index=days), 4)["AAA"]
    assert units.iloc[0] == pytest.approx(0.04)                # 2% a day over 4 days: about 4%


def spy_days(preds, strat, start_held=None):
    """Run SpyParkedPicker day by day, filling everything; returns each day's targets."""
    cols = list(preds.columns) + ["SPY"]
    held, out = dict(start_held or {}), []
    for i in range(len(preds)):
        w = strat.target_weights(pd.DataFrame(index=preds.index[: i + 1], columns=cols), held=held)
        held = {s: v for s, v in w.items() if v > 0}
        out.append(held)
    return out


def test_money_waits_in_spy_and_a_pick_must_beat_spy_by_more_than_four_orders_cost():
    days = pd.bdate_range("2021-01-04", periods=8)
    preds = pd.DataFrame({"SMALL": 0.012, "BIG": np.nan}, index=days)     # predicted gains over SPY
    strat = SpyParkedPicker(preds, 3, 1, BINANCE, 50)
    assert strat.hurdle == pytest.approx(2 * round_trip_hurdle(BINANCE, 45))          # about 1.9%
    log = spy_days(preds, strat)
    assert log[0] == {"SPY": pytest.approx(0.90)}               # +1.2% over SPY doesn't pay 4 orders

    preds.loc[days[2]:days[4], "BIG"] = 0.05                    # days 2-4: one stock looks great
    preds.loc[days[5]:, "BIG"] = -0.01                          # then it doesn't
    strat = SpyParkedPicker(preds, 3, 1, BINANCE, 50)
    log = spy_days(preds, strat)
    assert log[1] == {"SPY": pytest.approx(0.90)}
    assert log[2] == {"BIG": pytest.approx(0.90)}               # SPY sold to pay for the pick
    assert log[4] == {"BIG": pytest.approx(0.90)}               # held for its 3 days
    assert log[5] == {"SPY": pytest.approx(0.90)}               # sold, and the money goes back to SPY


def test_spy_is_not_traded_while_the_picks_stay_the_same():
    days = pd.bdate_range("2021-01-04", periods=3)
    preds = pd.DataFrame({"AAA": 0.0}, index=days)
    strat = SpyParkedPicker(preds, 5, 2, BINANCE, 50)
    w = strat.target_weights(pd.DataFrame(index=days[:1], columns=["AAA", "SPY"]), held={"SPY": 0.87})
    assert w["SPY"] == pytest.approx(0.87)                      # drifted from 0.90: no top-up, no fee


def daily_rows(pred, actual, days=60, per_day=50):
    idx = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=days), range(per_day)])
    return pd.Series(pred, index=idx), pd.Series(actual, index=idx)


def test_calibration_shrinks_over_confident_predictions_to_their_real_size():
    rng = np.random.default_rng(3)
    p = rng.normal(0, 0.02, 3000)
    pred, actual = daily_rows(p, 0.3 * p + rng.normal(0, 0.002, 3000))       # really worth 30% of the forecast
    a, b = calibrate(pred, actual)
    assert b == pytest.approx(0.3, abs=0.05) and abs(a) < 0.003


def test_calibration_never_flips_or_stretches_predictions():
    rng = np.random.default_rng(4)
    p = rng.normal(0, 0.02, 3000)
    a, b = calibrate(*daily_rows(p, -p))                                       # the model was backwards
    assert b == 0.0                                                            # so its ranking is ignored
    a, b = calibrate(*daily_rows(p, 3 * p))
    assert b == 1.0                                                            # never trusted more than 1:1
    assert calibrate(pd.Series(dtype=float), pd.Series(dtype=float)) == (0.0, 0.0)


def test_calibration_uses_each_days_top_picks_and_caps_huge_outliers():
    pred, actual = daily_rows(np.tile(np.arange(50.0), 60) / 1000, 0.0)
    actual[actual.index[49]] = 50.0                                            # one +5,000% outlier on a top pick
    a, b = calibrate(pred, actual, top=5, clip=0.30)
    assert a + b * 0.049 < 0.30                                                # capped: it can't dominate


def test_rows_are_built_only_where_the_stock_may_be_bought():
    opens, closes, volumes, spy = prices(n=60)
    frames = feature_frames(opens, closes, closes, volumes, spy)
    mask = pd.DataFrame(False, index=closes.index, columns=closes.columns)
    mask.iloc[-5:, 1] = True
    X = to_rows(frames, mask)
    assert len(X) == 5 and set(X.index.get_level_values(1)) == {"BBB"} and list(X.columns) == FEATURES
