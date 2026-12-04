"""Live trading with the trade-picker AI (live.strategy: ai_spy, picker_live.py). A fake broker and
made-up forecasts stand in for Binance and the model: nothing goes over the network, no order is
placed anywhere, and no real model is trained (except where a test says so)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

import live_trade as lt
import picker_live as pl
import research_picker_final as final
from data import Market

CAL = pd.bdate_range("2026-01-05", periods=40)           # winter: 15:00 UTC is 10:00 New York
PRICES = {"SPY": 100.0, "AAA": 50.0, "BBB": 20.0}
INFO = {"year": 2026, "rows": 852_067, "a": 0.0015, "b": 0.60}


def config(strategy="ai_spy", cap=1000.0) -> dict:
    cfg = yaml.safe_load((lt.ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(stocks=["SPY"], crypto=[], benchmark="SPY")
    cfg["live"].update(capital_cap=cap, strategy=strategy, check_every_hour=False)
    return cfg


def make_market() -> tuple[Market, lt.Pool]:
    closes = pd.DataFrame({s: [p] * len(CAL) for s, p in PRICES.items()}, index=CAL)
    zero = closes * 0.0
    m = Market(closes.copy(), closes, closes.copy(), closes.copy(), zero, zero.copy())
    return m, lt.Pool(["AAA", "BBB"], closes[["AAA", "BBB"]].notna())


class Broker:
    """Fills everything at fixed prices, no fees."""
    has_stocks = True

    def __init__(self, wallet=None):
        self.wallet, self.cash, self.sent = dict(wallet or {}), 5000.0, []

    def min_notional(self, s):
        return 5.0

    def can_trade(self, s, side):
        return True

    def round_qty(self, s, q, up=False):
        return q

    def snapshot(self, also=()):
        return lt.Snapshot(dict(PRICES), 0.0, self.cash, {s: self.wallet.get(s, 0.0) for s in PRICES})

    def buy(self, symbol, usd, snap):
        self.sent.append(("BUY", symbol, round(usd, 2)))
        self.wallet[symbol] = self.wallet.get(symbol, 0.0) + usd / PRICES[symbol]
        self.cash -= usd
        return lt.Fill(symbol, "BUY", usd / PRICES[symbol], usd, 0.0, "FILLED", "b", PRICES[symbol])

    def sell(self, symbol, qty):
        self.sent.append(("SELL", symbol, round(qty, 6)))
        self.wallet[symbol] -= qty
        self.cash += qty * PRICES[symbol]
        return lt.Fill(symbol, "SELL", qty, qty * PRICES[symbol], 0.0, "FILLED", "s", PRICES[symbol])


def forecasts(table: dict):
    """A fake forecasts_for: table maps a decision day's position in CAL (or None = every day) to forecasts."""
    def fake(cfg, day, log=None):
        k = CAL.get_loc(pd.Timestamp(day))
        return pd.Series(table.get(k, table.get(None, {})), dtype=float).sort_values(ascending=False), INFO
    return fake


def run_day(k, broker, state, cfg=None):
    """The live run on the session after CAL[k]: it decides at CAL[k]'s close."""
    m, pool = make_market()
    now = datetime(*CAL[k + 1].timetuple()[:3], 15, 0, tzinfo=timezone.utc)
    saved = []
    res = lt.run_cycle(cfg or config(), m, now, broker, state, execute=True, confirm=lambda text: True,
                       save=lambda s: saved.append(json.loads(json.dumps(s, default=float))), pool=pool)
    return res, saved[-1] if saved else state


# ----------------------------------------------------------------------------- settings and limits

def test_the_live_ai_uses_exactly_the_setting_that_was_tested_once():
    s = config()["ai_spy"]
    assert (s["horizon"], s["slots"], s["margin"]) == (final.HORIZON, final.SLOTS, final.MARGIN)
    assert s["invested"] == config()["daily"]["invested"] == 0.90     # the test's 90% invested


def test_only_ai_mode_may_put_91_percent_in_one_symbol_and_the_kill_switch_is_unchanged():
    ai, daily = lt.live_limits(config("ai_spy")), lt.live_limits(config("daily"))
    assert ai.max_position_pct == 0.91 and daily.max_position_pct == 0.25
    assert ai.max_drawdown_kill_pct == daily.max_drawdown_kill_pct == 0.20
    assert {k: v for k, v in vars(ai).items() if k != "max_position_pct"} == \
           {k: v for k, v in vars(daily).items() if k != "max_position_pct"}


# ----------------------------------------------------------------------------- the year's model

def test_the_years_model_learns_only_from_outcomes_known_before_that_year():
    cal = pd.bdate_range("2024-06-03", "2026-03-31")
    h, known = 10, np.ones(len(cal), bool)
    helper, val, train = pl.year_rows(cal, cal, 2026, h, known)
    for i in np.flatnonzero(helper):
        assert cal[i + 1 + h] < pd.Timestamp("2025-01-01")          # sold before 2025 began
    for i in np.flatnonzero(train):
        assert cal[i + 1 + h] < pd.Timestamp("2026-01-01")          # sold before 2026 began
    assert (cal[val] >= pd.Timestamp("2025-01-01")).all() and val.sum() > 200   # calibrated on 2025
    assert not (cal[train] >= pd.Timestamp("2026-01-01")).any()
    assert train[np.flatnonzero(train).max()] and not train[np.flatnonzero(train).max() + 1]


def test_the_model_is_trained_once_a_year_then_reused(tmp_path):
    calls = []

    def fake_train(w, year, horizon, log):
        calls.append(year)
        return {"year": year, "horizon": horizon, "a": 0.0, "b": 1.0, "rows": 1, "model": None}

    for year in (2026, 2026, 2027):
        pl.year_model(config(), None, year, tmp_path, log=lambda m: None, train=fake_train)
    assert calls == [2026, 2027]
    path = tmp_path / "model_2026_h10.joblib"
    assert json.loads((tmp_path / "model_2026_h10.json").read_text())["year"] == 2026
    old = joblib.load(path)
    joblib.dump({**old, "sklearn": "0.0"}, path)                    # saved by another scikit-learn
    pl.year_model(config(), None, 2026, tmp_path, log=lambda m: None, train=fake_train)
    assert calls == [2026, 2027, 2026]


class OnesModel:
    def predict(self, X):
        return np.ones(len(X))


def test_todays_forecasts_cover_only_calm_stocks_of_5_dollars_or_more():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2025-01-01", periods=320)
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (320, 3)), axis=0)), index=days,
                          columns=["AAA", "BBB", "CHEAP"])
    closes["CHEAP"] = 4.0 * closes["CHEAP"] / 100
    w = {"opens": closes, "closes": closes, "raw_closes": closes, "volumes": closes * 0 + 1e6,
         "spy": closes["AAA"].rename("SPY"), "eligible": closes.notna(), "calendar": days}
    m = {"a": 0.001, "b": 0.5, "model": OnesModel()}
    day = days[-1]
    got = pl.forecast_day(w, day, m, 10)
    assert set(got.index) == {"AAA", "BBB"}                         # CHEAP is under $5
    vol60 = closes.pct_change().iloc[-60:].std()
    assert got["AAA"] == pytest.approx(0.001 + 0.5 * vol60["AAA"] * np.sqrt(10), rel=1e-4)


# ----------------------------------------------------------------------------- live decisions

def test_money_waits_in_spy_until_a_forecast_clears_the_bar(monkeypatch):
    # bar at $1,000: 2 x (2 x $0.45 fee / $900 + 2 x 0.10% slippage) + 1% margin = 1.6%
    monkeypatch.setattr(pl, "forecasts_for", forecasts({None: {"AAA": 0.005, "BBB": 0.0159}}))
    b = Broker()
    res, state = run_day(0, b, None)
    assert b.sent == [("BUY", "SPY", 900.0)]                        # 90% in SPY, nothing in a stock
    assert "waits in SPY" in res["text"] and "Best forecasts today: BBB +1.6%, AAA +0.5%" in res["text"]
    assert "must beat SPY by more than 1.6%" in res["text"]

    monkeypatch.setattr(pl, "forecasts_for", forecasts({None: {"AAA": 0.005, "BBB": 0.017}}))
    b = Broker()
    res, state = run_day(0, b, None)
    assert b.sent == [("BUY", "BBB", 900.0)]                        # the one pick, 90%: allowed in this mode
    assert "AI expects it to make +1.7% more than SPY" in res["text"]


def test_a_pick_is_held_10_trading_days_across_separate_runs_then_money_goes_back_to_spy(monkeypatch):
    monkeypatch.setattr(pl, "forecasts_for", forecasts({0: {"BBB": 0.05}, None: {"BBB": -0.01}}))
    b, state = Broker(), None
    for k in range(11):                                             # one run per trading day, saved in between
        _, state = run_day(k, b, state)
        if k == 0:
            assert b.sent == [("BUY", "BBB", 900.0)] and state["ai_entry"] == {"BBB": str(CAL[0].date())}
        elif k < 10:
            assert len(b.sent) == 1                                 # held: no sell, no SPY, no fees
    assert b.sent[1:] == [("SELL", "BBB", 45.0), ("BUY", "SPY", 900.0)]   # 10 days later: sold, back to SPY
    assert state["ai_entry"] == {}


def test_stocks_bought_before_the_switch_are_judged_like_picks_bought_that_day(monkeypatch):
    monkeypatch.setattr(pl, "forecasts_for", forecasts({None: {"AAA": 0.005, "BBB": -0.005}}))
    b = Broker(wallet={"AAA": 3.6, "BBB": 9.0})                     # $180 each, from the dip rule
    state = lt.new_state(1000.0, "2026-01-02")
    state.update(cash=640.0, positions={"AAA": 3.6, "BBB": 9.0})
    _, state = run_day(0, b, state)
    assert b.sent == []                                             # held, no new pick, SPY not bought yet
    assert state["ai_entry"] == {"AAA": str(CAL[0].date()), "BBB": str(CAL[0].date())}
    _, state = run_day(9, b, state)
    assert b.sent == []                                             # 9 trading days: still held
    res, state = run_day(10, b, state)
    assert b.sent == [("SELL", "BBB", 9.0), ("BUY", "SPY", 720.0)]  # BBB no longer expected to beat SPY
    assert state["ai_entry"] == {"AAA": str(CAL[10].date())}        # AAA still is: kept, its 10 days restart
    assert "Held 10 trading days; the AI no longer expects it to beat SPY (-0.5%)" in res["text"]


def test_the_kill_switch_still_sells_everything_and_asks_the_ai_nothing(monkeypatch):
    def never(*a, **k):
        raise AssertionError("no forecasts after the kill switch")
    monkeypatch.setattr(pl, "forecasts_for", never)
    b = Broker(wallet={"SPY": 9.0})
    state = lt.new_state(1000.0, "2026-01-02")
    state.update(cash=100.0, positions={"SPY": 9.0},
                 guard={"peak_equity": 1400.0, "prev_equity": 1000.0, "killed": False, "events": []})
    _, state = run_day(0, b, state)
    assert b.sent == [("SELL", "SPY", 9.0)] and state["guard"]["killed"]


def test_missing_prices_for_the_ai_stop_the_run_and_nothing_is_sent(monkeypatch):
    def not_ready(*a, **k):
        raise pl.NotReady("The prices for 2026-01-05 aren't all in yet")
    monkeypatch.setattr(pl, "forecasts_for", not_ready)
    b = Broker()
    with pytest.raises(lt.StopLive, match="aren't all in yet"):
        run_day(0, b, None)
    assert b.sent == []


def test_ai_mode_decides_once_a_day_like_the_daily_runs_without_hourly_checks(monkeypatch):
    monkeypatch.setattr(pl, "forecasts_for", forecasts({None: {"AAA": 0.005}}))
    b = Broker()
    _, state = run_day(0, b, None)
    res, _ = run_day(0, b, state)                                   # the 18:45 run, same decision day
    assert res["status"] == "done" and len(b.sent) == 1


def test_trying_another_strategy_is_for_dry_runs_only(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(lt, "make_client", lambda *a, **k: pytest.fail("no Binance connection may be made"))
    for mode in ("--live", "--arm", "--check"):
        assert lt.main([mode, "--strategy", "ai_spy"]) == 2
    assert not (tmp_path / "armed.json").exists()
