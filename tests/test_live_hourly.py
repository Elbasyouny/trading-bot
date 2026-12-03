"""Live trading with live.check_every_hour: the daily rule checked every hour with the price right now.
Fake brokers and fake prices: nothing goes over the network and no order is placed anywhere."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import live_trade as lt
import universe
from tests.test_live_daily import NOW, DailyBroker, config, make_market, path, pool_of


def hourly_config(cap=1000.0) -> dict:
    cfg = config(cap)
    cfg["live"]["check_every_hour"] = True
    return cfg


def setup(today_move=-0.08):
    """DIP has risen calmly every day; right now it is down 8% today."""
    m = make_market({"AAA": path(), "BTCUSDT": path(), "DIP": path(), "CALM": path()})
    last = {s: float(m.raw_closes[s].iloc[-2]) for s in m.closes}
    now = {**last, "DIP": last["DIP"] * (1 + today_move)}
    return m, now, pool_of(m, ["DIP", "CALM"])


def run(cfg, m, broker, pool, prices, state=None, now=NOW):
    return lt.run_cycle(cfg, m, now, broker, state, execute=True, confirm=lambda t: True, pool=pool, live_prices=prices)


def test_every_hour_buys_a_dip_seen_in_todays_price():
    m, now, pool = setup()
    b = DailyBroker(now)
    res = run(hourly_config(), m, b, pool, now)
    assert b.sent == [("BUY", "DIP", 180.0)]
    assert "Every-hour check at 10:00 New York" in res["text"] and "why: 2-day RSI" in res["text"]
    once_a_day = DailyBroker(now)
    run(config(), m, once_a_day, pool, now)            # the daily bot only looks at closing prices
    assert once_a_day.sent == []


def test_one_check_per_hour_then_again_the_next_hour():
    m, now, pool = setup(today_move=0.0)
    b = DailyBroker(now)
    saved = []
    cfg = hourly_config()
    first = lt.run_cycle(cfg, m, NOW, b, None, execute=True, pool=pool, live_prices=now,
                         save=lambda s: saved.append(s))
    state = saved[-1]
    again = lt.run_cycle(cfg, m, NOW + timedelta(minutes=20), b, state, execute=True, pool=pool, live_prices=now)
    assert first["status"] == "traded" and again["status"] == "done"
    later = lt.run_cycle(cfg, m, NOW + timedelta(hours=1), b, state, execute=True, pool=pool, live_prices=now)
    assert later["status"] == "traded"


def test_the_daily_order_limit_counts_every_check_of_the_day():
    m, now, pool = setup()
    b = DailyBroker(now)
    state = lt.new_state(1000.0, "2026-11-20")
    state["orders_today"] = {"day": "2026-11-27", "n": 10}     # 10 orders already sent today
    run(hourly_config(), m, b, pool, now, state)
    assert b.sent == []


def test_falling_3_percent_since_the_first_check_stops_buys_for_the_day():
    m, now, pool = setup()
    b = DailyBroker(now)
    state = lt.new_state(1000.0, "2026-11-20")
    state.update(cash=960.0, guard_day="2026-11-27", day_start_equity=1000.0)
    res = run(hourly_config(), m, b, pool, now, state)
    assert b.sent == [] and state["frozen_day"] == "2026-11-27"
    assert "no new buys for the rest of today" in res["text"]


def test_without_yahoo_prices_pool_stocks_are_not_bought_and_with_no_prices_at_all_it_stops():
    m, now, pool = setup()
    b = DailyBroker(now)
    run(hourly_config(), m, b, pool, {})               # only Binance's prices (config stocks): DIP unknown now
    assert b.sent == []
    b.snapshot = lambda also=(): lt.Snapshot({"BTCUSDT": now["BTCUSDT"]}, 5000.0, 0.0, {})
    try:
        run(hourly_config(), m, b, pool, {})
        raise AssertionError("should have stopped")
    except lt.StopLive as e:
        assert "No live stock prices" in str(e)
    assert b.sent == []


def test_the_window_asks_once_then_checks_every_hour_until_the_close(tmp_path):
    m, now, pool = setup()
    clock = [NOW]                                       # Friday 10:00 New York; a half day: closes 13:00
    asked, brokers = [], []

    def typed(phrase):
        asked.append(phrase)
        return True

    def make_broker():
        brokers.append(DailyBroker(now))
        return brokers[-1]

    def sleep(seconds):
        clock[0] += timedelta(seconds=seconds)

    code = lt.live_every_hour(hourly_config(), m, pool, make_broker, lambda: now, typed,
                              now_fn=lambda: clock[0], sleep=sleep, folder=tmp_path)
    assert code == 0 and asked == ["REAL ORDERS EVERY HOUR UP TO $1,000"]
    checks = [b for b in brokers[1:]]                    # brokers[0] made the plan shown before asking
    assert len(checks) == 3                              # 10:00, 11:00 and 12:00; 13:00 is after the close
    assert sum(len(b.sent) for b in checks) >= 1
    assert brokers[0].sent == []                         # showing the plan sent nothing


def test_nothing_runs_without_the_typed_confirmation(tmp_path):
    m, now, pool = setup()
    brokers = []
    code = lt.live_every_hour(hourly_config(), m, pool, lambda: brokers.append(DailyBroker(now)) or brokers[-1],
                              lambda: now, lambda phrase: False, now_fn=lambda: NOW, sleep=lambda s: None,
                              folder=tmp_path)
    assert code == 2 and all(b.sent == [] for b in brokers)


def test_yahoo_prices_from_before_todays_open_are_ignored():
    now = datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc)           # 10:00 New York
    t = lambda h, mi: int(datetime(2026, 11, 27, h, mi, tzinfo=timezone.utc).timestamp())   # noqa: E731
    resp = {"quoteResponse": {"result": [
        {"symbol": "BRK-B", "regularMarketPrice": 500.0, "regularMarketTime": t(14, 59)},   # 9:59 today
        {"symbol": "OLD", "regularMarketPrice": 10.0, "regularMarketTime": t(14, 0)},      # 9:00: pre-market
        {"symbol": "ZERO", "regularMarketPrice": 0, "regularMarketTime": t(14, 59)}]}}
    got = universe.parse_quotes(resp, {"BRK-B": "BRK.B", "OLD": "OLD", "ZERO": "ZERO"}, now)
    assert got == {"BRK.B": 500.0}


def test_scheduled_live_runs_have_their_own_start_every_hour_so_each_wakes_the_pc(tmp_path):
    import re
    import xml.etree.ElementTree as ET
    import pandas as pd
    from scheduler import live_task_xml
    xml = live_task_xml(tmp_path / "pythonw.exe", tmp_path, pd.Timestamp("2026-11-30").date())
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    root = ET.fromstring(re.sub(r"^<\?xml[^>]*\?>", "", xml))         # well-formed XML
    triggers = root.findall("t:Triggers/t:CalendarTrigger", ns)
    assert [t.find("t:StartBoundary", ns).text for t in triggers] == [
        f"2026-11-30T{h}:45:00+03:00" for h in range(17, 24)]          # 17:45, 18:45 ... 23:45 Kuwait
    for t in triggers:                                                 # Monday to Friday only
        days = [d.tag.split("}")[1] for d in t.find("t:ScheduleByWeek/t:DaysOfWeek", ns)]
        assert days == ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    assert "Repetition" not in xml               # Windows doesn't wake the PC for a trigger's repeats
    assert root.find("t:Settings/t:WakeToRun", ns).text == "true"
    assert root.find("t:Settings/t:StartWhenAvailable", ns).text == "false"
    assert root.find("t:Actions/t:Exec/t:Arguments", ns).text == "live_trade.py --live --scheduled"


def test_scheduling_live_before_the_runs_starts_the_same_day(monkeypatch):
    from datetime import date
    import scheduler
    sent = {}

    def fake_run(cmd, **kw):          # instead of schtasks: keep the task definition, create nothing
        if "/XML" in cmd:
            sent["xml"] = open(cmd[cmd.index("/XML") + 1], encoding="utf-16").read()
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(lt, "is_armed", lambda cfg: True)
    monkeypatch.setattr(scheduler.subprocess, "run", fake_run)
    assert scheduler.install_live() == 0
    assert f"<StartBoundary>{date.today().isoformat()}T17:45:00+03:00</StartBoundary>" in sent["xml"]
    assert "<StartWhenAvailable>false</StartWhenAvailable>" in sent["xml"]   # a missed run never starts late
