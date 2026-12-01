"""Live trading with the DAILY strategy and the wider stock pool. Fake brokers and fake downloads
stand in for Binance and Yahoo: nothing goes over the network and no order is placed anywhere."""
from __future__ import annotations

import json
from datetime import date, datetime, time, timezone

import numpy as np
import pandas as pd
import pytest
import yaml

import live_trade as lt
import universe
from binance_api import BinanceClient
from data import Market
from risk import Order, RiskLimits

LAST = pd.Timestamp("2026-11-25")                                  # Wednesday; Thursday 26th is Thanksgiving
CAL = pd.bdate_range(end=LAST, periods=260).append(pd.DatetimeIndex([pd.Timestamp("2026-11-27")]))
NOW = datetime(2026, 11, 27, 15, 0, tzinfo=timezone.utc)          # Friday 10:00 New York (a half day)


def path(last_moves=(), drift=0.002) -> np.ndarray:
    """A price that rises `drift` a day, then makes the given moves; then today's (unfinished) row."""
    moves = [drift] * (260 - len(last_moves)) + list(last_moves)
    p = 100 * np.cumprod([1 + m for m in moves])
    return np.append(p, p[-1])


def make_market(cols: dict) -> Market:
    closes = pd.DataFrame(cols, index=CAL)
    zero = closes * 0.0
    return Market(closes.copy(), closes, closes.copy(), closes.copy(), zero, zero.copy())


def config(cap=1000.0) -> dict:
    cfg = yaml.safe_load((lt.ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(stocks=["AAA"], crypto=["BTCUSDT"], benchmark="AAA")
    cfg["live"].update(capital_cap=cap, strategy="daily", check_every_hour=False)
    return cfg


class DailyBroker:
    """Fills at the given live prices; remembers which stocks it was asked to quote."""
    has_stocks = True

    def __init__(self, live: dict, wallet=None):
        self.live, self.wallet = live, dict(wallet or {})
        self.sent, self.quoted, self.cash = [], [], 5000.0

    def min_notional(self, s):
        return 5.0

    def can_trade(self, s, side):
        return True

    def round_qty(self, s, q, up=False):
        return q

    def snapshot(self, also=()):
        self.quoted += list(also)
        syms = ["AAA", "BTCUSDT", *also]
        return lt.Snapshot({s: self.live[s] for s in syms}, self.cash, 0.0, {s: self.wallet.get(s, 0.0) for s in syms})

    def quotes(self, symbols):
        self.quoted += list(symbols)
        return {s: self.live[s] for s in symbols}

    def buy(self, symbol, usd, snap):
        self.sent.append(("BUY", symbol, round(usd, 2)))
        qty = usd / self.live[symbol]
        self.wallet[symbol] = self.wallet.get(symbol, 0.0) + qty
        self.cash -= usd
        return lt.Fill(symbol, "BUY", qty, usd, 0.0, "FILLED", "b", self.live[symbol])

    def sell(self, symbol, qty):
        self.sent.append(("SELL", symbol, round(qty, 6)))
        self.wallet[symbol] -= qty
        self.cash += qty * self.live[symbol]
        return lt.Fill(symbol, "SELL", qty, qty * self.live[symbol], 0.0, "FILLED", "s", self.live[symbol])


def run(cfg, m, broker, pool, state=None):
    return lt.run_cycle(cfg, m, NOW, broker, state, execute=True, confirm=lambda text: True, pool=pool)


def pool_of(m: Market, symbols, blocked=()) -> lt.Pool:
    eligible = m.closes.notna()
    for s in blocked:
        eligible[s] = False
    return lt.Pool(list(symbols), eligible)


def test_daily_live_buys_a_dip_from_the_pool_and_says_why():
    m = make_market({"AAA": path(), "BTCUSDT": path(), "DIP": path([-0.03, -0.03]),
                     "PENNY": path([-0.04, -0.04]), "CALM": path()})
    b = DailyBroker({s: float(m.raw_closes[s].iloc[-2]) for s in m.closes})
    res = run(config(), m, b, pool_of(m, ["DIP", "PENNY", "CALM"], blocked=["PENNY"]))
    assert res["day"] == "2026-11-25"
    assert b.sent == [("BUY", "DIP", 180.0)]          # 18% of $1,000; PENNY dipped more but may not be bought
    assert "DIP" in b.quoted                           # a live price was asked for the pool stock it buys
    assert "why: 2-day RSI" in res["text"]


def test_daily_live_sells_a_pool_stock_after_the_bounce_at_its_live_price():
    m = make_market({"AAA": path(), "BTCUSDT": path(), "HELD": path([-0.03, -0.03, 0.05])})
    b = DailyBroker({s: float(m.raw_closes[s].iloc[-2]) for s in m.closes}, wallet={"HELD": 1.5})
    state = lt.new_state(1000.0, "2026-11-20")
    state.update(cash=1000.0 - 150.0, positions={"HELD": 1.5})
    res = run(config(), m, b, pool_of(m, ["HELD"]), state)
    assert b.quoted[0] == "HELD"                       # valued at its live price, not yesterday's close
    assert b.sent == [("SELL", "HELD", 1.5)]
    assert "it bounced" in res["text"]


def test_a_held_pool_stock_that_has_not_bounced_is_kept():
    m = make_market({"AAA": path(), "BTCUSDT": path(), "HELD": path([-0.03, -0.03, -0.01])})
    b = DailyBroker({s: float(m.raw_closes[s].iloc[-2]) for s in m.closes}, wallet={"HELD": 1.5})
    state = lt.new_state(1000.0, "2026-11-20")
    state.update(cash=850.0, positions={"HELD": 1.5})
    run(config(), m, b, pool_of(m, ["HELD"]), state)
    assert not [o for o in b.sent if o[1] == "HELD"]   # no top-up, no sell


def test_a_pool_stock_without_its_latest_price_cannot_hold_back_the_decision_day():
    late = path([-0.03, -0.03])
    late[-2] = np.nan                                  # Yahoo hasn't got Wednesday for it yet
    m = make_market({"AAA": path(), "BTCUSDT": path(), "LATE": late})
    b = DailyBroker({s: 100.0 for s in m.closes})
    res = run(config(), m, b, pool_of(m, ["LATE"]))
    assert res["day"] == "2026-11-25" and b.sent == []


def test_the_bot_stops_if_it_holds_something_it_cannot_price():
    m = make_market({"AAA": path(), "BTCUSDT": path()})
    b = DailyBroker({"AAA": 100.0, "BTCUSDT": 100.0, "GONE": np.nan})
    state = lt.new_state(1000.0, "2026-11-20")
    state.update(cash=900.0, positions={"GONE": 1.0})
    b.snapshot = lambda also=(): lt.Snapshot({"AAA": 100.0, "BTCUSDT": 100.0}, 5000.0, 0.0, {})
    with pytest.raises(lt.StopLive, match="No price for GONE"):
        run(config(), m, b, pool_of(m, []), state)
    assert b.sent == []


# ----------------------------------------------------------------------------- half days

def test_half_days_close_at_1pm_new_york():
    assert lt.us_close_time(date(2026, 11, 27)) == time(13, 0)    # day after Thanksgiving
    assert lt.us_close_time(date(2026, 12, 24)) == time(13, 0)    # Thursday Dec 24
    assert lt.us_close_time(date(2025, 7, 3)) == time(13, 0)      # Thursday Jul 3
    assert lt.us_close_time(date(2026, 11, 30)) == time(16, 0)    # a normal Monday


def test_no_orders_after_a_half_days_early_close():
    m = make_market({"AAA": path(), "BTCUSDT": path(), "DIP": path([-0.03, -0.03])})
    b = DailyBroker({s: 100.0 for s in m.closes})
    late = datetime(2026, 11, 27, 18, 30, tzinfo=timezone.utc)   # 13:30 New York: closed since 13:00
    with pytest.raises(lt.StopLive, match="half day"):
        lt.run_cycle(config(), m, late, b, None, execute=True, confirm=lambda t: True, pool=pool_of(m, ["DIP"]))
    assert b.sent == []


# ----------------------------------------------------------------------------- Binance stock rules

class ListClient:
    """Answers the stock list call like Binance (S0 can't be bought in fractions)."""
    has_keys = True

    def __init__(self):
        self.calls = []

    def request(self, method, path, params=None, signed=False, api_key=False):
        self.calls.append((method, path, dict(params or {})))
        return {"symbols": [{"symbol": f"S{i}", "tradability": "BUY_SELL", "fractionable": i != 0,
                             "stepSize": "0.000000001", "minNotional": "5.00"} for i in range(30)]}

    def equity_rules(self, symbols):
        return BinanceClient.equity_rules(self, symbols)


def test_many_stocks_need_one_call_for_their_rules():
    c = ListClient()
    rules = BinanceClient.equity_rules(c, [f"S{i}" for i in range(25)])
    assert c.calls == [("GET", "/sapi/v1/equity/market/exchangeInfo", {})]      # read-only, once
    assert len(rules) == 25 and rules["S3"]["min_notional"] == 5.0


def test_stocks_that_cannot_be_owned_in_fractions_are_never_bought():
    cfg = config()
    cfg.update(stocks=["S1"], crypto=[])
    broker = lt.BinanceBroker(ListClient(), cfg, extra_stocks=[f"S{i}" for i in range(25)])
    assert not broker.can_trade("S0", "BUY") and broker.can_trade("S0", "SELL")
    assert broker.can_trade("S2", "BUY")
    assert not broker.can_trade("S29", "BUY")         # not in the pool: not the bot's to trade


class WalletClient(ListClient):
    """Wallet balances and stock orders like Binance; remembers the stock orders sent."""

    def __init__(self, spot, funding=None):
        super().__init__()
        self.spot, self.funding, self.orders = spot, funding or {}, []

    def spot_balances(self):
        return dict(self.spot)

    def funding_balances(self):
        return dict(self.funding)

    def equity_quote(self, s):
        return {"bidPrice": "9.99", "askPrice": "10.01"}

    def equity_market_buy(self, symbol, notional, quote_asset, wallet, cid):
        self.orders.append((symbol, notional, quote_asset, wallet))
        return {"status": "S", "orderId": "1"}

    def equity_wait(self, order_id):
        return {"status": "FILLED", "filledQty": "0.9", "avgFilledPrice": "10", "fee": "0"}


def usdc_config():
    cfg = config()
    cfg.update(stocks=["S1"], crypto=[])
    cfg["live"].update(cash_asset="USDT", stock_cash_asset="USDC")
    return cfg


def test_stocks_are_paid_in_usdc_while_crypto_stays_on_usdt():
    # Binance refused quoteAsset=USDT for stocks (error 486201) on the first real order, 2026-11-27.
    c = WalletClient({"USDT": 50.0, "USDC": 20.0})
    broker = lt.BinanceBroker(c, usdc_config())
    snap = broker.snapshot()
    assert (snap.spot_cash, snap.stock_spot_cash, snap.funding_cash) == (50.0, 20.0, 0.0)
    broker.buy("S1", 9.0, snap)
    assert c.orders == [("S1", "9", "USDC", "MAIN")]          # USDC from the Spot wallet


def test_with_usdt_but_no_usdc_no_stock_order_is_sent():
    c = WalletClient({"USDT": 50.0})
    broker = lt.BinanceBroker(c, usdc_config())
    state = lt.new_state(50.0, "2026-11-20")
    fills = lt.execute_orders([Order("S1", 0.9, 10.0)], broker, broker.snapshot(), state, 50.0,
                              RiskLimits(**usdc_config()["risk"]), set(), save=lambda s: None)
    assert fills == [] and c.orders == []


# ----------------------------------------------------------------------------- the pool's price files

def frame(days, start=10.0) -> pd.DataFrame:
    close = np.linspace(start, start * 1.2, len(days))
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Adj Close": close,
                         "Volume": 1e6, "Dividends": 0.0, "Stock Splits": 0.0}, index=days)


def test_new_days_are_added_unless_a_split_or_dividend_changed_the_old_ones():
    days = pd.bdate_range("2026-11-02", "2026-11-25")
    full = frame(days)
    old, new = full.iloc[:-3], full.iloc[-6:]
    merged = universe.merge_new_days(old, new)
    assert merged.index.equals(days)
    split = new.copy()
    split.loc[days[-1], "Stock Splits"] = 10.0
    assert universe.merge_new_days(old, split) is None
    dividend = new.copy()
    dividend.loc[days[-2], "Dividends"] = 0.5
    assert universe.merge_new_days(old, dividend) is None
    rescaled = new.copy()
    rescaled[["Close", "Adj Close"]] /= 10                     # Yahoo re-scaled everything after a split
    assert universe.merge_new_days(old, rescaled) is None


def test_update_downloads_only_stale_stocks_and_never_saves_an_unfinished_day(tmp_path, monkeypatch):
    monkeypatch.setattr(universe, "UNIVERSE_DIR", tmp_path)
    days = pd.bdate_range("2026-10-01", "2026-11-27")          # the 27th is still trading
    full = frame(days)
    full.loc[:"2026-11-24"].to_csv(tmp_path / "OLD.csv")
    full.loc[:"2026-11-25"].to_csv(tmp_path / "FRESH.csv")
    asked = []

    def fake_download(symbols, threads=4, **kw):
        asked.append((list(symbols), kw.get("start"), kw.get("end")))
        idx = days[(days >= pd.Timestamp(kw["start"])) & (days < pd.Timestamp(kw["end"]))]
        return {s: full.loc[idx] for s in symbols}

    monkeypatch.setattr(universe, "_download", fake_download)
    missing = universe.update_history(["OLD", "FRESH"], "2026-11-25", log=lambda m: None)
    assert missing == []
    assert asked == [(["OLD"], "2026-10-26", "2026-11-26")]   # only the stale one, up to the 25th
    saved = pd.read_csv(tmp_path / "OLD.csv", index_col=0, parse_dates=True)
    assert saved.index[-1] == pd.Timestamp("2026-11-25") and len(saved) == len(full.loc[:"2026-11-25"])


def test_add_pool_puts_the_pool_on_the_market_calendar(tmp_path, monkeypatch):
    monkeypatch.setattr(universe, "UNIVERSE_DIR", tmp_path)
    monkeypatch.setattr(universe, "POOL_JSON", tmp_path / "pool.json")
    m = make_market({"AAA": path(), "BTCUSDT": path()})
    big = frame(CAL[:-1], start=50.0)
    big["Volume"] = 1e6                                         # $50M+ a day: may be bought
    small = frame(CAL[:-1], start=0.5)                          # under $1: may not
    big.to_csv(tmp_path / "BIG.csv")
    small.to_csv(tmp_path / "TINY.csv")
    (tmp_path / "pool.json").write_text(json.dumps(["AAA", "BIG", "TINY"]))
    wide, pool = lt.add_pool(config(), m, LAST)
    assert pool.symbols == ["BIG", "TINY"]                      # AAA is already in config.yaml
    assert wide.closes.index.equals(m.closes.index)
    assert bool(pool.eligible.at[LAST, "BIG"]) and not bool(pool.eligible.at[LAST, "TINY"])
    assert bool(pool.eligible.at[LAST, "AAA"])


def test_a_sell_leaves_no_unsellable_crumbs_but_a_partial_sell_keeps_the_rest():
    # Bought 0.09272678 MDT (the fill, 8 decimals); the wallet holds 0.092726776 (9 decimals) and the
    # sell is for that: 0.000000004 of a share would stay on the books and take a slot forever.
    state = lt.new_state(50.0, "2026-11-20")
    state["positions"]["MDT"] = 0.09272678
    lt.apply_fill(state, lt.Fill("MDT", "SELL", 0.092726776, 9.10, 0.17, "FILLED", "1", 98.0))
    assert state["positions"]["MDT"] == 0.0
    state["positions"]["KO"] = 0.2
    lt.apply_fill(state, lt.Fill("KO", "SELL", 0.1, 9.0, 0.17, "FILLED", "2", 95.0))
    assert abs(state["positions"]["KO"] - 0.1) < 1e-12
