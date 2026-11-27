"""Tests for live_trade.py and binance_api.py. A fake broker and a fake HTTP connection stand in
for Binance: nothing goes over the network and no order is ever placed anywhere.

Run from the project folder:   .venv\\Scripts\\python -m pytest
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import pytest
import yaml

import live_trade as lt
from binance_api import BinanceClient, BinanceError, floor_to_step, fmt_decimal, load_env
from data import Market
from risk import RiskLimits
from tests.helpers import CRYPTO, STOCKS, AlwaysBuy, demo_prices

CAP = 1000.0


def config(cap: float = CAP) -> dict:
    cfg = yaml.safe_load((lt.ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(stocks=list(STOCKS), crypto=list(CRYPTO), benchmark="AAA")
    cfg["live"].update(capital_cap=cap, strategy="baseline")
    return cfg


def market() -> Market:
    opens, closes = demo_prices()
    zero = (closes * 0.0).fillna(0.0)
    return Market(opens, closes, opens.copy(), closes.copy(), zero, zero.copy())


DAY = pd.Timestamp("2018-06-05")           # a Tuesday: decisions use Monday's close


def during_session(day=DAY, hour_utc: int = 15) -> datetime:
    return datetime(day.year, day.month, day.day, hour_utc, 0, tzinfo=timezone.utc)   # 11:00 New York (summer)


class AlwaysCash(AlwaysBuy):
    def target_weights(self, closes_hist, llm_scores=None, held=None):
        return pd.Series(0.0, index=closes_hist.columns)


class FakeBroker:
    """Fills every order at the given price, minus a 0.1% fee taken in coins/shares."""
    has_stocks = True

    def __init__(self, m: Market, spot_cash=5000.0, funding_cash=0.0, wallet=None, stock_status="FILLED"):
        self.prices = m.raw_closes.loc[DAY - pd.Timedelta(days=1)].to_dict()
        self.spot_cash, self.funding_cash = spot_cash, funding_cash
        self.wallet = dict(wallet or {})
        self.stock_status = stock_status
        self.sent = []

    def min_notional(self, s):
        return 5.0 if s in CRYPTO else 1.0

    def can_trade(self, s, side):
        return True

    def snapshot(self, also=()):
        return lt.Snapshot(dict(self.prices), self.spot_cash, self.funding_cash,
                           {s: self.wallet.get(s, 0.0) for s in self.prices})

    def buy(self, symbol, usd, snap):
        self.sent.append(("BUY", symbol, round(usd, 6)))
        px = self.prices[symbol]
        status = "FILLED" if symbol in CRYPTO else self.stock_status
        if symbol in CRYPTO or snap.funding_cash < usd:
            self.spot_cash -= usd
        else:
            self.funding_cash -= usd
        qty = usd / px * 0.999
        self.wallet[symbol] = self.wallet.get(symbol, 0.0) + qty
        return lt.Fill(symbol, "BUY", qty, usd, usd * 0.001, status, f"id{len(self.sent)}", px)

    def sell(self, symbol, qty):
        self.sent.append(("SELL", symbol, round(qty, 9)))
        px = self.prices[symbol]
        self.wallet[symbol] = self.wallet.get(symbol, 0.0) - qty
        if symbol in CRYPTO:
            self.spot_cash += qty * px * 0.999
        else:
            self.funding_cash += qty * px * 0.999
        return lt.Fill(symbol, "SELL", qty, qty * px * 0.999, qty * px * 0.001, "FILLED", f"id{len(self.sent)}", px)

    def check_order(self, o):
        px = self.prices[o["symbol"]]
        return lt.Fill(o["symbol"], o["side"], 100 / px, 100.0, 0.0, "FILLED", o["order_id"], px)


@pytest.fixture(autouse=True)
def always_buy(monkeypatch):
    monkeypatch.setattr(lt, "make_strategy", lambda cfg, llama: AlwaysBuy())


def live_run(cfg, m, broker, state=None, now=None, confirm=lambda text: True, saves=None):
    saved = saves if saves is not None else []
    return lt.run_cycle(cfg, m, now or during_session(), broker, state, execute=True, confirm=confirm,
                        save=lambda s: saved.append(json.loads(json.dumps(s, default=float))))


def holdings_value(state, prices):
    return sum(q * prices[s] for s, q in state["positions"].items())


# ----------------------------------------------------------------------------- the gates

def test_dry_run_sends_nothing():
    m, b = market(), FakeBroker(market())
    res = lt.run_cycle(config(), m, during_session(), b, None, execute=False)
    assert res["status"] == "plan" and res["orders"]
    assert b.sent == []


def test_no_typed_confirmation_sends_nothing():
    m, b = market(), FakeBroker(market())
    saves = []
    with pytest.raises(lt.StopLive, match="Not confirmed"):
        live_run(config(), m, b, confirm=lambda text: False, saves=saves)
    assert b.sent == [] and saves == []


@pytest.mark.parametrize("now", [
    datetime(2018, 6, 5, 3, 0, tzinfo=timezone.utc),      # 23:00 New York: closed
    datetime(2018, 6, 5, 13, 0, tzinfo=timezone.utc),     # 09:00 New York: not open yet
    datetime(2018, 6, 9, 15, 0, tzinfo=timezone.utc),     # Saturday
])
def test_refuses_when_the_us_market_is_closed(now):
    m, b = market(), FakeBroker(market())
    with pytest.raises(lt.StopLive, match="market|session"):
        live_run(config(), m, b, now=now)
    assert b.sent == []


def test_each_decision_day_is_traded_only_once():
    m, b = market(), FakeBroker(market())
    state = lt.new_state(CAP, "x")
    live_run(config(), m, b, state)
    n = len(b.sent)
    assert n > 0
    res = live_run(config(), m, b, state)
    assert res["status"] == "done" and len(b.sent) == n


# ----------------------------------------------------------------------------- money limits

def test_cap_holds_even_when_the_account_has_much_more_cash():
    m, b = market(), FakeBroker(market(), spot_cash=100_000.0)
    state = lt.new_state(50.0, "x")
    live_run(config(cap=50.0), m, b, state)
    assert sum(usd for side, _, usd in b.sent if side == "BUY") <= 50.0 + 1e-9
    assert holdings_value(state, b.prices) <= 50.0
    assert state["cash"] >= 0


def test_cap_holds_even_after_big_profits():
    """The bot's ledger has $10,000 of profits in cash, so the strategy wants to invest about $9,500.
    The hard cap check right before each order must still stop the holdings at $50."""
    m, b = market(), FakeBroker(market(), spot_cash=100_000.0)
    state = lt.new_state(50.0, "x")
    state["cash"] = 10_000.0
    live_run(config(cap=50.0), m, b, state)
    assert 0 < sum(usd for side, _, usd in b.sent if side == "BUY") <= 50.0 + 1e-9


def test_buys_never_exceed_the_wallet_cash():
    m, b = market(), FakeBroker(market(), spot_cash=120.0)
    state = lt.new_state(CAP, "x")
    live_run(config(), m, b, state)
    assert sum(usd for side, _, usd in b.sent if side == "BUY") <= 120.0 + 1e-9
    assert b.spot_cash >= -1e-9


def test_every_order_respects_the_risk_guard_and_the_cap():
    m, b = market(), FakeBroker(market())
    state = lt.new_state(CAP, "x")
    saves = []
    res = live_run(config(), m, b, state, saves=saves)
    lim = RiskLimits(**config()["risk"])
    assert len(b.sent) <= lim.max_orders_per_day
    for side, sym, usd in b.sent:
        assert sym in STOCKS + CRYPTO and usd <= lim.max_order_value
    held = {s: q * b.prices[s] for s, q in state["positions"].items()}
    assert max(held.values()) <= lim.max_position_pct * CAP + 1e-6
    assert sum(v for s, v in held.items() if s in CRYPTO) <= lim.max_crypto_pct * CAP + 1e-6
    assert len(saves) >= len(res["fills"])                          # saved after every fill


# ----------------------------------------------------------------------------- whose coins are they?

def test_the_bot_never_sells_what_it_did_not_buy(monkeypatch):
    monkeypatch.setattr(lt, "make_strategy", lambda cfg, llama: AlwaysCash())
    m = market()
    b = FakeBroker(m, wallet={"BTCUSDT": 1.0, "AAA": 50.0})          # your own coins and shares
    live_run(config(), m, b, lt.new_state(CAP, "x"))
    assert b.sent == []


def test_ledger_follows_the_wallet_if_you_sold_by_hand(monkeypatch):
    monkeypatch.setattr(lt, "make_strategy", lambda cfg, llama: AlwaysCash())
    m = market()
    b = FakeBroker(m, wallet={"AAA": 6.0})
    state = lt.new_state(CAP, "x")
    state["positions"] = {"AAA": 10.0}                               # the bot bought 10, you sold 4
    live_run(config(), m, b, state)
    assert b.sent == [("SELL", "AAA", 6.0)]


# ----------------------------------------------------------------------------- kill switch and open orders

def test_kill_switch_sells_everything_and_buys_nothing():
    m = market()
    b = FakeBroker(m, wallet={"AAA": 3.0, "BTCUSDT": 0.5})
    state = lt.new_state(CAP, "x")
    state["positions"] = {"AAA": 3.0, "BTCUSDT": 0.5}
    state["cash"] = 0.0
    state["guard"] = {"peak_equity": 1e9, "prev_equity": 1e9, "killed": False, "events": []}
    live_run(config(), m, b, state)
    assert sorted(s for side, s, _ in b.sent) == ["AAA", "BTCUSDT"]
    assert all(side == "SELL" for side, _, _ in b.sent)
    assert state["guard"]["killed"] is True


def test_a_stock_order_still_open_is_counted_once_when_it_finishes():
    m = market()
    b = FakeBroker(m, stock_status="ACCEPTED")
    state = lt.new_state(CAP, "x")
    with pytest.raises(lt.StopLive, match="still ACCEPTED"):
        live_run(config(), m, b, state)
    assert len(state["open_orders"]) == 1
    assert state["last_decision_day"] is None                        # the day isn't finished
    cash_before = state["cash"]
    b.stock_status = "FILLED"
    live_run(config(), m, b, state)                                  # next run: resolves it, then carries on
    assert state["open_orders"] == []
    assert state["cash"] <= cash_before - 100.0 + 1e-9               # the 100 from check_order, counted once


# ----------------------------------------------------------------------------- the Binance client

class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self.text = status, json.dumps(payload)


class FakeSession:
    def __init__(self, payload=None, status=200):
        self.calls, self.payload, self.status = [], payload if payload is not None else {}, status

    def request(self, method, url, headers=None, timeout=None):
        self.calls.append((method, url, dict(headers or {})))
        return FakeResponse(self.status, self.payload)


def test_signature_matches_binances_documented_example():
    c = BinanceClient("key", "NhqPtmdSJYdKjVHjA7PZj4Mge3R5YNiP1e3UZjInClVN65XAbvqqM6A7H5fATj0j")
    query = "symbol=LTCBTC&side=BUY&type=LIMIT&timeInForce=GTC&quantity=1&price=0.1&recvWindow=5000&timestamp=1499827319559"
    assert c.sign(query) == "c8db56825ae71d6d79447849e617115f4a920fa2acdcab2b053c4b2838bd6b71"


@pytest.mark.parametrize("method, path", [
    ("POST", "/sapi/v1/margin/order"),                # margin trading
    ("POST", "/fapi/v1/order"),                       # futures
    ("POST", "/sapi/v1/capital/withdraw/apply"),      # withdrawals
    ("POST", "/sapi/v1/asset/transfer"),              # transfers
    ("POST", "/sapi/v1/margin/loan"),                 # borrowing
])
def test_dangerous_endpoints_cannot_be_called(method, path):
    s = FakeSession()
    c = BinanceClient("key", "secret", session=s)
    with pytest.raises(PermissionError):
        c.request(method, path, signed=True)
    assert s.calls == []


def test_log_never_contains_the_key_secret_or_signature(tmp_path):
    s = FakeSession({"orderId": 1, "status": "FILLED", "executedQty": "0.001", "cummulativeQuoteQty": "60", "fills": []})
    c = BinanceClient("MYAPIKEY123", "MYSECRET456", session=s, log_file=tmp_path / "api.jsonl", clock=lambda: 1.0)
    c.spot_market_order("BTCUSDT", "BUY", quote_qty="60", client_id="tb-1")
    text = (tmp_path / "api.jsonl").read_text()
    assert "MYAPIKEY123" not in text and "MYSECRET456" not in text and "signature" not in text
    assert "quoteOrderQty" in text and '"status": "FILLED"' in text          # request and response are there
    method, url, headers = s.calls[0]
    assert method == "POST" and "/api/v3/order?" in url and "signature=" in url
    assert headers == {"X-MBX-APIKEY": "MYAPIKEY123"}


def test_spot_orders_are_plain_market_orders():
    s = FakeSession({"orderId": 1})
    c = BinanceClient("k", "s", session=s)
    c.spot_market_order("BTCUSDT", "BUY", quote_qty="25.5", client_id="tb-1")
    url = s.calls[0][1]
    assert "type=MARKET" in url and "quoteOrderQty=25.5" in url and "newOrderRespType=FULL" in url
    assert "quantity=" not in url
    with pytest.raises(ValueError):
        c.spot_market_order("BTCUSDT", "BUY", quantity="1", quote_qty="1")


def test_stock_buy_is_a_plain_dollar_amount_market_order():
    s = FakeSession({"status": "S", "orderId": "u-1", "clientOrderId": "tb-1"})
    c = BinanceClient("k", "s", session=s)
    c.equity_market_buy("AAPL", "12.50", "USDT", "CARD", "tb-" + "a" * 32)
    url = s.calls[0][1]
    assert "/sapi/v1/equity/order/place?" in url
    for part in ("side=BUY", "orderType=MARKET", "notional=12.50", "tokenize=false", "quoteAsset=USDT", "walletType=CARD"):
        assert part in url
    assert "quantity=" not in url and "price=" not in url and "tradingSession=" not in url


def test_binance_errors_are_raised():
    s = FakeSession({"code": -2010, "msg": "Account has insufficient balance"}, status=400)
    c = BinanceClient("k", "s", session=s)
    with pytest.raises(BinanceError, match="insufficient balance"):
        c.spot_market_order("BTCUSDT", "BUY", quote_qty="10")


@pytest.mark.parametrize("change, problem", [
    ({"enableWithdrawals": True}, "withdrawals"),
    ({"ipRestrict": False}, "IP restriction"),
    ({"enableFutures": True}, "futures"),
    ({"enableSpotAndMarginTrading": False}, "trading is not enabled"),
])
def test_unsafe_api_keys_are_refused(change, problem):
    good = {"ipRestrict": True, "enableReading": True, "enableSpotAndMarginTrading": True,
            "enableWithdrawals": False, "enableFutures": False, "enableMargin": False}
    c = BinanceClient("k", "s", session=FakeSession({**good, **change}))
    problems = lt.check_api_key(c, need_trading=True)
    assert any(problem in p for p in problems)
    assert lt.check_api_key(BinanceClient("k", "s", session=FakeSession(good)), need_trading=True) == []


def test_quantities_are_rounded_down_to_the_step_without_exponents():
    assert fmt_decimal(floor_to_step(0.123456789, "0.00001")) == "0.12345"
    assert fmt_decimal(floor_to_step(0.0000123, "0.00000001")) == "0.0000123"
    assert fmt_decimal(floor_to_step(5.0, "1")) == "5"


def test_live_schedule_is_weekdays_during_us_hours_and_never_catches_up(tmp_path):
    from scheduler import live_task_xml
    xml = live_task_xml(tmp_path / "pythonw.exe", tmp_path, pd.Timestamp("2026-11-30").date())
    assert "<StartBoundary>2026-11-30T17:45:00+03:00</StartBoundary>" in xml
    assert "<Monday /><Tuesday /><Wednesday /><Thursday /><Friday />" in xml and "Saturday" not in xml
    assert "<StartWhenAvailable>false</StartWhenAvailable>" in xml
    assert "<Arguments>live_trade.py --live --scheduled</Arguments>" in xml
    assert "<WakeToRun>true</WakeToRun>" in xml                          # wakes a sleeping PC
    assert "WakeToRun" not in task_xml_paper(tmp_path)                   # paper trading doesn't need to


def task_xml_paper(tmp_path):
    from scheduler import task_xml
    return task_xml(tmp_path / "pythonw.exe", tmp_path, pd.Timestamp("2026-11-30").date())


def test_scheduled_live_run_needs_arming(tmp_path, monkeypatch):
    monkeypatch.setattr(lt, "LIVE_DIR", tmp_path)
    assert not lt.is_armed(config(cap=50.0))
    (tmp_path / "armed.json").write_text(json.dumps({"capital_cap": 50.0}))
    assert lt.is_armed(config(cap=50.0))
    assert not lt.is_armed(config(cap=200.0))           # raising the cap needs arming again


# ----------------------------------------------------------------------------- Binance's minimum and step (testnet bug)

class StepBroker:
    """Like Binance: BTC trades in steps of 0.00001, every order must be worth at least $5."""
    has_stocks = False

    def __init__(self, refuse=None):
        self.sent, self.refuse = [], refuse or {}

    def min_notional(self, s):
        return 5.0

    def can_trade(self, s, side):
        return True

    def round_qty(self, s, q, up=False):
        import math
        units = q / 0.00001
        return (math.ceil(units - 1e-9) if up else math.floor(units + 1e-9)) * 0.00001

    def sell(self, s, qty):
        if s in self.refuse:
            raise self.refuse[s]
        self.sent.append(("SELL", s, round(qty, 8)))
        return lt.Fill(s, "SELL", qty, qty * 60600, 0.0, "FILLED", "x", 60600)

    def buy(self, s, usd, snap):
        self.sent.append(("BUY", s, round(usd, 2)))
        return lt.Fill(s, "BUY", usd / 1700, usd, 0.0, "FILLED", "y", 1700)

    def snapshot(self, also=()):
        return lt.Snapshot({"BTCUSDT": 60600.0, "ETHUSDT": 1700.0}, 1000.0, 0.0, {})


def execute(broker, orders, positions):
    state = lt.new_state(1000.0, "x")
    state["positions"] = dict(positions)
    snap = lt.Snapshot({"BTCUSDT": 60600.0, "ETHUSDT": 1700.0}, 1000.0, 0.0, {})
    return lt.execute_orders(orders, broker, snap, state, 1000.0, RiskLimits(), set(CRYPTO), lambda s: None), state


def test_a_5_dollar_trim_is_rounded_up_to_clear_binances_minimum():
    """What the testnet demo hit: $5 of BTC rounded DOWN to the 0.00001 step is 0.00008 BTC = $4.85,
    which Binance refuses. The bot must round UP instead (0.00009 BTC = $5.45)."""
    from risk import Order
    b = StepBroker()
    execute(b, [Order("BTCUSDT", -5.0 / 60600, 60600.0)], {"BTCUSDT": 0.00165})
    assert b.sent == [("SELL", "BTCUSDT", 0.00009)]


def test_dust_too_small_to_sell_is_skipped_and_the_other_orders_still_go():
    from risk import Order
    b = StepBroker()
    execute(b, [Order("BTCUSDT", -0.00008, 60600.0), Order("ETHUSDT", 50 / 1700, 1700.0)], {"BTCUSDT": 0.00008})
    assert b.sent == [("BUY", "ETHUSDT", 50.0)]


def test_an_order_binance_refuses_is_skipped_and_the_others_still_go():
    from risk import Order
    b = StepBroker(refuse={"BTCUSDT": BinanceError(400, -1013, "Filter failure: NOTIONAL")})
    fills, state = execute(b, [Order("BTCUSDT", -0.001, 60600.0), Order("ETHUSDT", 50 / 1700, 1700.0)],
                           {"BTCUSDT": 0.001})
    assert b.sent == [("BUY", "ETHUSDT", 50.0)]
    assert state["positions"]["BTCUSDT"] == 0.001                   # nothing recorded for the refused order


def test_account_level_problems_still_stop_everything():
    from risk import Order
    b = StepBroker(refuse={"BTCUSDT": BinanceError(401, -2015, "Invalid API-key, IP, or permissions for action.")})
    with pytest.raises(BinanceError):
        execute(b, [Order("BTCUSDT", -0.001, 60600.0), Order("ETHUSDT", 50 / 1700, 1700.0)], {"BTCUSDT": 0.001})
    assert b.sent == []


class RulesOnlyClient:
    has_keys = True

    def spot_rules(self, symbols):
        return {"BTCUSDT": {"base": "BTC", "quote": "USDT", "step": "0.00001", "min_qty": 0.00001,
                            "min_notional": 5.0, "trading": True}}


def test_real_spot_fees_are_counted():
    """The testnet charges no fees; real Binance takes 0.1%: in BTC on a buy, in USDT on a sell."""
    cfg = config()
    cfg["crypto"] = ["BTCUSDT"]
    broker = lt.BinanceBroker(RulesOnlyClient(), cfg, testnet=True)
    buy = broker._spot_fill("BTCUSDT", "BUY", {
        "orderId": 1, "status": "FILLED", "executedQty": "0.00100", "cummulativeQuoteQty": "60.00",
        "fills": [{"price": "60000", "qty": "0.00100", "commission": "0.000001", "commissionAsset": "BTC"}]})
    assert buy.qty == pytest.approx(0.000999)            # the fee came out of the coins received
    assert buy.value == pytest.approx(60.00) and buy.fee == pytest.approx(0.06)
    sell = broker._spot_fill("BTCUSDT", "SELL", {
        "orderId": 2, "status": "FILLED", "executedQty": "0.00099", "cummulativeQuoteQty": "59.40",
        "fills": [{"price": "60000", "qty": "0.00099", "commission": "0.0594", "commissionAsset": "USDT"}]})
    assert sell.qty == pytest.approx(0.00099)
    assert sell.value == pytest.approx(59.40 - 0.0594)   # the fee came out of the dollars received


def test_env_file_parsing(tmp_path):
    p = tmp_path / ".env"
    p.write_text('# comment\nBINANCE_API_KEY = "abc"\nBINANCE_API_SECRET=def\n\nOTHER\n', encoding="utf-8")
    assert load_env(p) == {"BINANCE_API_KEY": "abc", "BINANCE_API_SECRET": "def"}
    assert load_env(tmp_path / "missing") == {}
