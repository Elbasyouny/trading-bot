"""The third paper account, "daily": the dip-buying strategy over the config symbols plus the pool."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

import paper_trade as pt
import universe
from data import Market

LAST = pd.Timestamp("2026-11-25")
CAL = pd.bdate_range(end=LAST, periods=260).append(pd.DatetimeIndex([pd.Timestamp("2026-11-27")]))
MORNING_AFTER_LAST = datetime(2026, 11, 26, 5, 0, tzinfo=timezone.utc)   # 08:00 Kuwait
MORNING_AFTER_NEXT = datetime(2026, 11, 28, 5, 0, tzinfo=timezone.utc)


def path(last_moves=(), drift=0.002) -> np.ndarray:
    moves = [drift] * (260 - len(last_moves)) + list(last_moves)
    p = 100 * np.cumprod([1 + m for m in moves])
    return np.append(p, p[-1])


def make_market(cols: dict) -> Market:
    closes = pd.DataFrame(cols, index=CAL)
    zero = closes * 0.0
    return Market(closes.copy(), closes, closes.copy(), closes.copy(), zero.fillna(0.0), zero.fillna(0.0))


def config() -> dict:
    cfg = yaml.safe_load((pt.ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(stocks=["AAA"], crypto=["BTCUSDT"], benchmark="AAA")
    cfg["paper"].update(run_llama_account=False, run_daily_account=True)
    return cfg


def daily_data(m: Market, pool: list[str], blocked=()):
    eligible = m.closes.notna()
    for s in blocked:
        eligible[s] = False
    core = [c for c in m.closes.columns if c not in pool]
    return m, (pool, eligible), pt.only(m, core)


def test_the_daily_account_buys_a_pool_dip_at_the_next_open_and_holds_it(tmp_path):
    wide, pool, core = daily_data(make_market({"AAA": path(), "BTCUSDT": path(), "DIP": path([-0.03, -0.03]),
                                               "PENNY": path([-0.04, -0.04])}), ["DIP", "PENNY"], blocked=["PENNY"])
    assert pt.run(config(), MORNING_AFTER_LAST, tmp_path, market=core, daily_data=(wide, pool)) == 0
    state = json.loads((tmp_path / "daily" / "state.json").read_text())
    assert [o[0] for o in state["account"]["pending"]] == ["DIP"]        # not PENNY: may not be bought
    assert (tmp_path / "baseline" / "state.json").exists()                # the other account still runs

    assert pt.run(config(), MORNING_AFTER_NEXT, tmp_path, market=core, daily_data=(wide, pool)) == 0
    state = json.loads((tmp_path / "daily" / "state.json").read_text())
    assert state["account"]["positions"]["DIP"] > 0                       # bought at Friday's open, still held
    trades = pd.read_csv(tmp_path / "daily" / "trades.csv")
    assert list(trades["symbol"]) == ["DIP"] and list(trades["side"]) == ["BUY"]
    assert abs(trades["value"].iloc[0] - 180) < 1                         # 18% of $1,000
    assert "daily" in pt.summary(config(), tmp_path)


def test_a_pool_stock_without_a_price_or_with_bad_data_cannot_block_the_daily_account(tmp_path):
    late = path([-0.03, -0.03])
    late[-2] = np.nan                                  # Yahoo hasn't got Wednesday for it
    jumpy = path()
    jumpy[-2] = jumpy[-3] * 3                          # a +200% day: bad data, but the account doesn't own it
    wide, pool, core = daily_data(make_market({"AAA": path(), "BTCUSDT": path(), "LATE": late, "JUMPY": jumpy}),
                                  ["LATE", "JUMPY"])
    assert pt.run(config(), MORNING_AFTER_LAST, tmp_path, market=core, daily_data=(wide, pool)) == 0
    eq = pd.read_csv(tmp_path / "daily" / "equity.csv")
    assert list(eq["date"]) == ["2026-11-25"]


def test_if_the_pool_cannot_load_the_other_accounts_still_run(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("Yahoo is down")
    monkeypatch.setattr(universe, "with_pool", broken)
    core = make_market({"AAA": path(), "BTCUSDT": path()})
    assert pt.run(config(), MORNING_AFTER_LAST, tmp_path, market=core) == 0
    assert (tmp_path / "baseline" / "state.json").exists()
    assert not (tmp_path / "daily" / "state.json").exists()            # waits for the next run


def test_the_daily_account_is_listed_only_when_switched_on():
    cfg = config()
    assert pt.account_names(cfg) == ["baseline", "daily"]
    cfg["paper"]["run_daily_account"] = False
    assert pt.account_names(cfg) == ["baseline"]
