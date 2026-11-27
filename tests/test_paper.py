"""Tests for paper_trade.py: which days get processed, catching up, splits, dividends, bad data.

Run from the project folder:   .venv\\Scripts\\python -m pytest
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import yaml

import paper_trade as pt
from data import Market
from engine import Account, Costs, step_day
from risk import RiskGuard, RiskLimits
from scheduler import task_xml
from tests.helpers import CRYPTO, STOCKS, AlwaysBuy, demo_prices

START = pd.Timestamp("2018-06-01")


def config() -> dict:
    cfg = yaml.safe_load((pt.ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(stocks=list(STOCKS), crypto=list(CRYPTO), benchmark="AAA")
    cfg["paper"]["run_llama_account"] = True
    cfg["paper"]["run_daily_account"] = False      # tested in test_paper_daily.py
    return cfg


def market(seed: int = 7) -> Market:
    opens, closes = demo_prices(seed=seed)
    zero = closes * 0.0
    return Market(opens=opens, closes=closes, raw_opens=opens.copy(), raw_closes=closes.copy(),
                  dividends=zero.fillna(0.0), splits=zero.fillna(0.0))


def copy_market(m: Market) -> Market:
    return Market(*(getattr(m, f).copy() for f in ("opens", "closes", "raw_opens", "raw_closes", "dividends", "splits")))


def kuwait_8am_after(day) -> datetime:
    """08:00 Kuwait (05:00 UTC) the morning after `day`: when the scheduled run happens."""
    d = pd.Timestamp(day) + pd.Timedelta(days=1)
    return datetime(d.year, d.month, d.day, 5, 0, tzinfo=timezone.utc)


def fake_llama(days, symbols):
    """Stand-in for Llama: pseudo-random scores that depend only on the day (like real news
    scores), so the llama account really differs from baseline."""
    rows = [np.random.default_rng(int(pd.Timestamp(d).strftime("%Y%m%d"))).uniform(-1, 1, len(symbols))
            for d in days]
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days), columns=symbols)


def nth_day(m: Market, n: int) -> pd.Timestamp:
    return m.closes.index[m.closes.index.get_loc(START) + n]


def run(cfg, m, day, folder) -> int:
    return pt.run(cfg, kuwait_8am_after(day), folder, market=m, llama_scores=fake_llama)


def read(folder, name, file):
    return (folder / name / file).read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- when is a day finished?

@pytest.mark.parametrize("now_utc, has_crypto, expected", [
    # Winter (New York = UTC-5). Wed 2026-11-25: the session ends 16:00 NY, we wait until 16:15 = 21:15 UTC.
    ("2026-11-25 21:14", False, False),
    ("2026-11-25 21:16", False, True),
    ("2026-11-25 21:16", True, False),       # crypto candle still open until midnight UTC
    ("2026-11-26 00:00", True, True),
    ("2026-11-26 05:00", True, True),        # 08:00 Kuwait the next morning
    ("2026-11-25 05:00", True, False),       # 08:00 Kuwait the same morning: session hasn't even started
])
def test_session_complete_winter(now_utc, has_crypto, expected):
    now = pd.Timestamp(now_utc, tz="UTC").to_pydatetime()
    assert pt.session_complete(pd.Timestamp("2026-11-25"), now, has_crypto) is expected


@pytest.mark.parametrize("now_utc, expected", [
    # Summer (New York = UTC-4): 16:15 NY = 20:15 UTC.
    ("2026-07-15 20:14", False),
    ("2026-07-15 20:16", True),
])
def test_session_complete_summer(now_utc, expected):
    now = pd.Timestamp(now_utc, tz="UTC").to_pydatetime()
    assert pt.session_complete(pd.Timestamp("2026-07-15"), now, has_crypto=False) is expected


# ----------------------------------------------------------------------------- first run and catching up

def test_first_run_only_decides_on_the_latest_day(tmp_path):
    cfg, m = config(), market()
    assert run(cfg, m, nth_day(m, 3), tmp_path) == 0
    for name in ("baseline", "llama"):
        eq = pd.read_csv(tmp_path / name / "equity.csv")
        assert list(eq["date"]) == [str(nth_day(m, 3).date())]
        assert eq["equity"].iloc[0] == cfg["paper"]["start_cash"]
        state = json.loads(read(tmp_path, name, "state.json"))
        assert state["account"]["positions"] == {}          # nothing bought yet...
        assert state["account"]["pending"]                  # ...but orders are waiting for the next open


def test_today_is_not_processed_before_the_session_ends(tmp_path):
    cfg, m = config(), market()
    day = nth_day(m, 5)
    d = day.date()
    during_session = datetime(d.year, d.month, d.day, 18, 0, tzinfo=timezone.utc)   # 1 pm New York
    pt.run(cfg, during_session, tmp_path, market=m, llama_scores=fake_llama)
    eq = pd.read_csv(tmp_path / "baseline" / "equity.csv")
    assert eq["date"].iloc[-1] == str(nth_day(m, 4).date())


def test_catching_up_equals_running_every_day(tmp_path):
    """Paper trading 40 days in one catch-up run must give exactly the same accounts as 40 daily runs."""
    cfg, m = config(), market()
    run(cfg, m, nth_day(m, 0), tmp_path / "catch_up")
    run(cfg, m, nth_day(m, 40), tmp_path / "catch_up")
    for n in range(41):
        run(cfg, m, nth_day(m, n), tmp_path / "daily")
    for name in ("baseline", "llama"):
        for file in ("state.json", "equity.csv", "trades.csv"):
            assert read(tmp_path / "catch_up", name, file) == read(tmp_path / "daily", name, file), (name, file)
    eq = pd.read_csv(tmp_path / "daily" / "baseline" / "equity.csv")
    assert len(eq) == 41
    trades = pd.read_csv(tmp_path / "daily" / "baseline" / "trades.csv")
    assert len(trades) > 5                                   # it really traded
    llama = pd.read_csv(tmp_path / "daily" / "llama" / "equity.csv")
    assert not np.allclose(llama["equity"], eq["equity"])   # the Llama scores made a difference


def test_paper_account_matches_the_engine_run_directly(tmp_path):
    """The baseline account is just engine.step_day day after day, like the backtest."""
    cfg, m = config(), market()
    run(cfg, m, nth_day(m, 0), tmp_path)
    run(cfg, m, nth_day(m, 60), tmp_path)
    paper = pd.read_csv(tmp_path / "baseline" / "equity.csv")["equity"].to_numpy()

    sc = cfg["strategy"]
    acct, guard = Account(cash=float(cfg["paper"]["start_cash"])), RiskGuard(RiskLimits(**cfg["risk"]), CRYPTO)
    strat = pt.make_strategy(cfg, llama=False)
    values = []
    for n in range(61):
        d = nth_day(m, n)
        i = m.closes.index.get_loc(d)
        eq, _ = step_day(acct, guard, strat, Costs(**cfg["costs"]), set(CRYPTO), d, m.raw_opens.loc[d],
                         m.closes.iloc[: i + 1], m.raw_closes.ffill().loc[d], sc["rebalance_every"], sc["min_trade_pct"])
        values.append(eq)
    assert np.array_equal(paper, np.array(values))


def test_running_twice_changes_nothing(tmp_path):
    cfg, m = config(), market()
    run(cfg, m, nth_day(m, 0), tmp_path)
    run(cfg, m, nth_day(m, 10), tmp_path)
    before = {f: read(tmp_path, "baseline", f) for f in ("state.json", "equity.csv", "trades.csv")}
    assert run(cfg, m, nth_day(m, 10), tmp_path) == 0
    assert before == {f: read(tmp_path, "baseline", f) for f in before}


def test_a_day_with_a_missing_price_waits_for_the_next_run(tmp_path):
    cfg, m = config(), market()
    run(cfg, m, nth_day(m, 0), tmp_path)
    m.raw_closes.loc[nth_day(m, 3), "BBB"] = np.nan          # Yahoo hasn't published BBB's close yet
    run(cfg, m, nth_day(m, 5), tmp_path)
    eq = pd.read_csv(tmp_path / "baseline" / "equity.csv")
    assert eq["date"].iloc[-1] == str(nth_day(m, 2).date())


def test_rows_left_by_a_crashed_run_are_dropped(tmp_path):
    cfg, m = config(), market()
    run(cfg, m, nth_day(m, 0), tmp_path)
    path = tmp_path / "baseline" / "equity.csv"
    path.write_text(path.read_text() + f"{nth_day(m, 1).date()},123,0,0,0,False\n")   # state never saw this day
    run(cfg, m, nth_day(m, 2), tmp_path)
    eq = pd.read_csv(path)
    assert list(eq["date"]) == [str(nth_day(m, n).date()) for n in range(3)]
    assert 123 not in set(eq["equity"])


# ----------------------------------------------------------------------------- bad data

def test_impossible_price_jump_stops_the_run_before_that_day(tmp_path):
    cfg, m = config(), market()
    run(cfg, m, nth_day(m, 0), tmp_path)
    m.raw_closes.loc[nth_day(m, 4), "CCC"] *= 3              # +200% in a day: a data error
    assert run(cfg, m, nth_day(m, 8), tmp_path) == 2
    eq = pd.read_csv(tmp_path / "baseline" / "equity.csv")
    assert eq["date"].iloc[-1] == str(nth_day(m, 3).date())  # the good days were still processed


# ----------------------------------------------------------------------------- splits and dividends

def split_view(m: Market, sym: str, day, ratio: float, record: bool = True) -> Market:
    """What Yahoo shows after a ratio-for-1 split of `sym` on `day`: every price, past ones too,
    in the new (smaller) share units, and the split listed on its date."""
    m2 = copy_market(m)
    for frame in (m2.opens, m2.closes, m2.raw_opens, m2.raw_closes):
        frame[sym] = frame[sym] / ratio
    if record:
        m2.splits.loc[pd.Timestamp(day), sym] = ratio
    return m2


def test_stock_split_converts_shares_and_keeps_the_value(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "make_strategy", lambda cfg, llama: AlwaysBuy())   # sure to hold AAA
    cfg, m = config(), market()
    cfg["paper"]["run_llama_account"] = False
    for folder in ("split", "no_split"):
        run(cfg, m, nth_day(m, 0), tmp_path / folder)
        run(cfg, m, nth_day(m, 5), tmp_path / folder)       # now holds AAA
    run(cfg, split_view(m, "AAA", nth_day(m, 8), 10), nth_day(m, 20), tmp_path / "split")
    run(cfg, m, nth_day(m, 20), tmp_path / "no_split")

    a = pd.read_csv(tmp_path / "split" / "baseline" / "equity.csv")
    b = pd.read_csv(tmp_path / "no_split" / "baseline" / "equity.csv")
    assert np.allclose(a["equity"], b["equity"], rtol=1e-9)  # the split changed nothing in value
    qa = json.loads(read(tmp_path / "split", "baseline", "state.json"))["account"]["positions"]["AAA"]
    qb = json.loads(read(tmp_path / "no_split", "baseline", "state.json"))["account"]["positions"]["AAA"]
    assert qb > 0 and qa == pytest.approx(10 * qb, rel=1e-9)


def test_unexplained_price_change_stops_the_run(tmp_path):
    cfg, m = config(), market()
    run(cfg, m, nth_day(m, 0), tmp_path)
    before = read(tmp_path, "baseline", "state.json")
    assert run(cfg, split_view(m, "AAA", nth_day(m, 3), 10, record=False), nth_day(m, 5), tmp_path) == 2
    assert read(tmp_path, "baseline", "state.json") == before


def test_dividends_are_paid_after_withholding_tax():
    m = market()
    day = nth_day(m, 1)
    m.dividends.loc[day, "AAA"] = 0.5
    acct = Account(cash=100.0, positions={"AAA": 10.0, "BBB": 5.0})
    rows = pt.credit_dividends(acct, m, day, withholding_pct=30)
    assert acct.cash == pytest.approx(100 + 10 * 0.5 * 0.7)
    assert rows == [{"date": day, "symbol": "AAA", "side": "DIVIDEND", "qty": 10.0, "price": 0.5,
                     "value": pytest.approx(3.5), "fee": pytest.approx(1.5)}]


# ----------------------------------------------------------------------------- the Llama news step

def test_llama_account_continues_without_ollama(tmp_path, monkeypatch):
    """Ollama not running: no crash, and the llama account trades exactly like baseline."""
    import llm
    import news
    monkeypatch.setattr(news, "update_news", lambda *a, **k: 0)
    monkeypatch.setattr(llm, "ollama_status", lambda model: (False, "Ollama isn't running."))
    cfg, m = config(), market()
    assert pt.run(cfg, kuwait_8am_after(nth_day(m, 0)), tmp_path, market=m) == 0
    assert pt.run(cfg, kuwait_8am_after(nth_day(m, 30)), tmp_path, market=m) == 0
    for file in ("equity.csv", "trades.csv"):
        assert read(tmp_path, "llama", file) == read(tmp_path, "baseline", file)


def test_a_broken_news_step_does_not_stop_the_run(tmp_path, monkeypatch):
    import llm
    import news

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(news, "update_news", broken)
    monkeypatch.setattr(llm, "ollama_status", lambda model: (True, "ready"))
    monkeypatch.setattr(llm, "score_new_headlines", broken)
    cfg, m = config(), market()
    assert pt.run(cfg, kuwait_8am_after(nth_day(m, 0)), tmp_path, market=m) == 0
    assert pt.run(cfg, kuwait_8am_after(nth_day(m, 10)), tmp_path, market=m) == 0


def test_llama_scores_are_used_when_ollama_is_ready(tmp_path, monkeypatch):
    import llm
    import news
    monkeypatch.setattr(news, "update_news", lambda *a, **k: 0)
    monkeypatch.setattr(llm, "ollama_status", lambda model: (True, "ready"))
    monkeypatch.setattr(llm, "score_new_headlines", lambda *a, **k: 0)
    monkeypatch.setattr(llm, "daily_llm_scores", lambda days, symbols, window_days=3: fake_llama(days, symbols))
    cfg, m = config(), market()
    pt.run(cfg, kuwait_8am_after(nth_day(m, 0)), tmp_path, market=m)
    pt.run(cfg, kuwait_8am_after(nth_day(m, 40)), tmp_path, market=m)
    assert read(tmp_path, "llama", "trades.csv") != read(tmp_path, "baseline", "trades.csv")


# ----------------------------------------------------------------------------- outputs and tools

def test_summary_and_rearm(tmp_path):
    cfg, m = config(), market()
    run(cfg, m, nth_day(m, 0), tmp_path)
    run(cfg, m, nth_day(m, 10), tmp_path)
    text = pt.summary(cfg, tmp_path)
    assert "baseline" in text and "llama" in text and "Buy & hold AAA" in text

    state = json.loads(read(tmp_path, "baseline", "state.json"))
    state["risk_guard"]["killed"] = True
    pt.save_state(tmp_path / "baseline", state)
    assert "KILLED" in pt.summary(cfg, tmp_path)
    assert pt.rearm(cfg, "baseline", tmp_path) == 0
    assert json.loads(read(tmp_path, "baseline", "state.json"))["risk_guard"]["killed"] is False


def test_run_lock_blocks_a_second_run(tmp_path):
    with pt.RunLock(tmp_path / ".lock"):
        with pytest.raises(pt.AlreadyRunning):
            with pt.RunLock(tmp_path / ".lock"):
                pass
    with pt.RunLock(tmp_path / ".lock"):                     # released after the first run finished
        pass


def test_scheduled_task_runs_at_8_kuwait_time_and_catches_up_missed_runs(tmp_path):
    xml = task_xml(tmp_path / "pythonw.exe", tmp_path, pd.Timestamp("2026-11-27").date())
    assert "<StartBoundary>2026-11-27T08:00:00+03:00</StartBoundary>" in xml
    assert "<StartWhenAvailable>true</StartWhenAvailable>" in xml
    assert "<Arguments>paper_trade.py</Arguments>" in xml
    assert f"<WorkingDirectory>{tmp_path}</WorkingDirectory>" in xml
