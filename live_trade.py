"""Live trading with your real Binance account. Nothing real happens unless YOU start it.

  python live_trade.py              DRY RUN: shows what the bot would do now. Sends no orders.
  python live_trade.py --strategy ai_spy   the same DRY RUN for another strategy (config.yaml is not changed).
  python live_trade.py --check      read-only test of your API key: its permissions and your balances.
  python live_trade.py --testnet    buys and sells a little crypto on the Binance spot TESTNET (fake money).
  python live_trade.py --live       REAL orders: shows the plan, then asks you to type a confirmation.
  python live_trade.py --arm        let scheduled runs (--live --scheduled) trade without typing each time.
  python live_trade.py --disarm     take that permission back.

With live.strategy: ai_spy, the trade-picker AI decides instead (picker_live.py): money waits in SPY,
and it buys one stock only when it expects it to beat SPY by more than the fees plus 1%. It decides
once per trading day (the first run after a US close); later runs that day do nothing.

With live.check_every_hour: true (daily strategy), the same rule is checked EVERY HOUR with the
price at that moment (Yahoo's live quotes for the ~500 stocks), so it can buy a dip the day it
happens and sell a stock the hour it bounces. live_trade.bat then keeps running until the close,
one check an hour, after ONE typed confirmation. Scheduled runs check once an hour too.

A live run (during US market hours, e.g. 17:45 Kuwait time):
  1. Downloads prices. The decision day is the latest finished US session, like paper trading.
     With live.strategy: daily, also brings the ~500-stock pool (data/universe/pool.json) up to that day.
  2. Reads your balances and live prices from Binance. The bot manages only its OWN money: a ledger
     that starts with live.capital_cap from config.yaml, plus the coins and shares it bought itself.
     Anything else in your account is not the bot's and is never touched.
  3. The same strategy, engine and risk guard as the backtest and the paper accounts decide:
     weekly (baseline/llama: every 5 trading days) or daily (DipBuyStrategy: every trading day).
  4. Sells first, then buys, as plain MARKET orders: crypto on Binance spot, stocks on Binance Stocks.

Hard rules, checked again right before every order, whatever the strategy or Llama says:
  - only the symbols in config.yaml (daily: plus the pool, plain company shares you can buy in
    fractions, no funds); only spot and plain stock orders (no margin, futures, loans);
  - the API key must have withdrawals DISABLED and IP restriction ON, or nothing is sent;
  - the bot's holdings never go above live.capital_cap; it never spends more than its own cash
    or more than the wallet holds;
  - at most risk.max_orders_per_day orders, none over risk.max_order_value;
  - each decision day is traded at most once, so running twice does nothing.
Every request to Binance and every response is logged in live/binance_api.jsonl (keys removed).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time as _time
import uuid
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from logging.handlers import RotatingFileHandler
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from binance_api import MAINNET, SPOT_TESTNET, BinanceClient, BinanceError, floor_to_step, fmt_decimal, load_env
from data import Market, load_market, only
from engine import Account, decide_orders
from paper_trade import (NEW_YORK, AlreadyRunning, RunLock, _write_atomic, latest_finished_day, make_daily_strategy,
                         make_strategy)
from risk import Order, RiskGuard, RiskLimits

ROOT = Path(__file__).resolve().parent
LIVE_DIR = ROOT / "live"
ENV_FILE = ROOT / ".env"
US_SAFE_START, US_SAFE_END = time(9, 35), time(15, 55)   # trade inside 9:30-16:00 New York, with a margin
KUWAIT = timezone(timedelta(hours=3))
FORBIDDEN_KEY_PERMISSIONS = {
    "enableWithdrawals": "withdrawals", "enableFutures": "futures", "enableMargin": "margin loans",
    "permitsUniversalTransfer": "universal transfer", "enableInternalTransfer": "internal transfer",
    "enableVanillaOptions": "options", "enablePortfolioMarginTrading": "portfolio margin"}
MIN_MARGIN = 1.05     # Binance checks its minimum order against a 5-minute average price: keep 5% room
# Binance refusals about ONE order (too small, wrong step, not enough balance, symbol halted): skip that
# order and go on. Anything else (bad key, IP, unsigned disclaimer, coin not accepted, rate limit) stops.
ORDER_REJECTED = {-1013, -2010, -1111, 486405, 486416, 486417, 486418, 486419, 486420, 486424,
                  486426, 486427, 486428, 486437, 486439}

log = logging.getLogger("live")


class StopLive(Exception):
    """A safety check failed. Nothing (more) is sent to Binance."""


@dataclass
class Snapshot:
    prices: dict          # symbol -> live price in USD
    spot_cash: float      # free cash (live.cash_asset) in the Spot wallet: pays for crypto, can pay for stocks
    funding_cash: float   # free stock cash (live.stock_cash_asset) in the Funding wallet: stock sells settle here
    wallet_qty: dict      # symbol -> quantity your wallets hold (None = the bot can't see it)
    stock_spot_cash: float | None = None   # stock cash in the Spot wallet when stocks pay in another coin
                                           # than crypto (USDC vs USDT); None = the same coin as spot_cash


@dataclass
class Fill:
    symbol: str
    side: str
    qty: float            # coins/shares actually added (BUY) or removed (SELL), after fees taken in coins
    value: float          # dollars paid (BUY) or received (SELL), after fees
    fee: float            # fees in dollars
    status: str
    order_id: str
    price: float = 0.0


@dataclass
class Pool:
    """The daily strategy's wider list of stocks (beyond config.yaml)."""
    symbols: list           # stock symbols added to the universe
    eligible: pd.DataFrame  # dates x symbols, True = may be BOUGHT that day ($1+, $10M+ a day); selling is always allowed


# ----------------------------------------------------------------------------- talking to Binance

class BinanceBroker:
    """Reads balances and prices, and sends plain MARKET orders. Stocks are skipped on the testnet
    (Binance has no stock sandbox)."""

    def __init__(self, client: BinanceClient, cfg: dict, testnet: bool = False, extra_stocks=()):
        self.c, self.testnet = client, testnet
        self.cash_asset = cfg["live"]["cash_asset"]                              # pays for crypto
        self.stock_cash = cfg["live"].get("stock_cash_asset") or self.cash_asset  # pays for stocks
        self.crypto = list(cfg["crypto"])
        self.stocks = [] if testnet else list(cfg["stocks"])
        self.extra = [] if testnet else [s for s in extra_stocks if s not in self.stocks]   # the daily pool
        self.spot_rules = self.c.spot_rules(self.crypto) if self.crypto else {}
        tradable = self.stocks + self.extra
        self.eq_rules = self.c.equity_rules(tradable) if (tradable and client.has_keys) else {}

    @property
    def has_stocks(self) -> bool:
        return bool(self.stocks)

    def min_notional(self, symbol: str) -> float:
        rules = self.spot_rules.get(symbol) or self.eq_rules.get(symbol) or {}
        return float(rules.get("min_notional", 5.0 if symbol in self.crypto else 1.0))

    def round_qty(self, symbol: str, qty: float, up: bool = False) -> float:
        """A quantity on the exchange's step: rounded down, or up when asked."""
        rules = self.spot_rules.get(symbol) or self.eq_rules.get(symbol) or {"step": "0.000000001"}
        step = Decimal(rules["step"])
        units = (Decimal(str(qty)) / step).to_integral_value(rounding=ROUND_UP if up else ROUND_DOWN)
        return float(units * step)

    def can_trade(self, symbol: str, side: str) -> bool:
        if symbol in self.spot_rules:
            return self.spot_rules[symbol]["trading"]
        if symbol in self.eq_rules:
            r = self.eq_rules[symbol]
            # Buys are dollar amounts: only stocks you can own in fractions.
            return r["tradability"] in ("BUY_SELL", side) and (side == "SELL" or r["fractionable"])
        return False

    def quotes(self, symbols) -> dict:
        """Live stock prices (middle of the best bid and ask). Stocks without a quote are left out."""
        prices = {}
        if not self.c.has_keys:
            return prices
        for s in symbols:
            if s not in self.stocks and s not in self.extra:
                continue
            q = self.c.equity_quote(s)
            if q and float(q.get("bidPrice") or 0) > 0 and float(q.get("askPrice") or 0) > 0:
                prices[s] = (float(q["bidPrice"]) + float(q["askPrice"])) / 2
        return prices

    def snapshot(self, also=()) -> Snapshot:
        """Balances, and live prices of the crypto, the config stocks and `also` (e.g. pool stocks held)."""
        stocks = self.stocks + [s for s in also if s in self.extra and s not in self.stocks]
        prices = {s: self.c.spot_price(s) for s in self.crypto}
        prices.update(self.quotes(stocks))
        spot = self.c.spot_balances() if self.c.has_keys else {}
        funding = self.c.funding_balances() if (self.c.has_keys and not self.testnet) else {}
        wallet = {s: spot.get(self.spot_rules[s]["base"], 0.0) for s in self.crypto}
        for s in stocks:        # stocks appear as assets named EQ_<ticker> (Binance Stocks docs)
            seen = [w[f"EQ_{s}"] for w in (funding, spot) if f"EQ_{s}" in w]
            wallet[s] = sum(seen) if seen else None
        stock_spot = None if self.stock_cash == self.cash_asset else spot.get(self.stock_cash, 0.0)
        return Snapshot(prices, spot.get(self.cash_asset, 0.0), funding.get(self.stock_cash, 0.0), wallet, stock_spot)

    def buy(self, symbol: str, usd: float, snap: Snapshot) -> Fill:
        amount = fmt_decimal(floor_to_step(usd, "0.01"))
        cid = new_client_id()
        if symbol in self.crypto:
            return self._spot_fill(symbol, "BUY", self.c.spot_market_order(symbol, "BUY", quote_qty=amount, client_id=cid))
        wallet = "CARD" if snap.funding_cash >= usd else "MAIN"
        return self._equity_fill(symbol, "BUY", self.c.equity_market_buy(symbol, amount, self.stock_cash, wallet, cid))

    def sell(self, symbol: str, qty: float) -> Fill:
        rules = self.spot_rules.get(symbol) or self.eq_rules.get(symbol) or {"step": "0.000000001"}
        q = fmt_decimal(floor_to_step(qty, rules["step"]))
        cid = new_client_id()
        if symbol in self.crypto:
            return self._spot_fill(symbol, "SELL", self.c.spot_market_order(symbol, "SELL", quantity=q, client_id=cid))
        return self._equity_fill(symbol, "SELL", self.c.equity_market_sell(symbol, q, self.stock_cash, cid))

    def check_order(self, order: dict) -> Fill:
        return self._equity_fill(order["symbol"], order["side"], {"status": "S", "orderId": order["order_id"]})

    def _spot_fill(self, symbol: str, side: str, r: dict) -> Fill:
        base, quote = self.spot_rules[symbol]["base"], self.spot_rules[symbol]["quote"]
        qty, total = float(r.get("executedQty", 0)), float(r.get("cummulativeQuoteQty", 0))
        price = total / qty if qty else 0.0
        fee_base = sum(float(f["commission"]) for f in r.get("fills", []) if f["commissionAsset"] == base)
        fee_quote = sum(float(f["commission"]) for f in r.get("fills", []) if f["commissionAsset"] == quote)
        other = {f["commissionAsset"] for f in r.get("fills", [])} - {base, quote}
        if other:
            log.info(f"    (fee paid in {', '.join(other)}; not counted in the bot's cash)")
        fee = fee_base * price + fee_quote
        if side == "BUY":
            return Fill(symbol, side, qty - fee_base, total + fee_quote, fee, r.get("status", "?"), str(r.get("orderId")), price)
        return Fill(symbol, side, qty + fee_base, total - fee_quote, fee, r.get("status", "?"), str(r.get("orderId")), price)

    def _equity_fill(self, symbol: str, side: str, ack: dict) -> Fill:
        if ack.get("status") != "S":
            raise BinanceError(200, ack.get("status"), f"stock order not accepted: {ack}")
        d = self.c.equity_wait(ack["orderId"])
        qty = float(d.get("filledQty") or 0)
        avg = float(d.get("avgFilledPrice") or 0)
        fee = float(d.get("fee") or 0)
        gross = float(d.get("filledTotal") or qty * avg)
        value = gross + fee if side == "BUY" else gross - fee
        return Fill(symbol, side, qty, value, fee, d.get("status", "?"), ack["orderId"], avg)


class OfflineBroker:
    """Dry run without API keys: the last close as the price, the ledger as the wallet."""
    has_stocks = True

    def __init__(self, market: Market, day, ledger: dict):
        self.market, self.day, self.ledger = market, day, ledger

    def min_notional(self, symbol: str) -> float:
        return 5.0

    def round_qty(self, symbol: str, qty: float, up: bool = False) -> float:
        return qty

    def can_trade(self, symbol: str, side: str) -> bool:
        return True

    def snapshot(self, also=()) -> Snapshot:
        px = self.market.raw_closes.loc[self.day].dropna().to_dict()
        return Snapshot(px, float("inf"), 0.0, {s: q for s, q in self.ledger.items()})

    def buy(self, *a, **k):
        raise StopLive("Dry run: no orders are ever sent.")

    sell = buy


def new_client_id() -> str:
    return "tb-" + uuid.uuid4().hex            # 35 characters: valid for spot and for stocks


# ----------------------------------------------------------------------------- checks

def check_api_key(client: BinanceClient, need_trading: bool) -> list[str]:
    """Problems with the API key's permissions (empty list = OK)."""
    r = client.api_restrictions()
    problems = [f"{label} permission is ON (turn it off)" for k, label in FORBIDDEN_KEY_PERMISSIONS.items() if r.get(k)]
    if not r.get("ipRestrict"):
        problems.append("IP restriction is OFF (restrict the key to your own IP address)")
    if need_trading and not r.get("enableSpotAndMarginTrading"):
        problems.append("trading is not enabled on this key")
    return problems


def us_close_time(d) -> time:
    """When the US market closes on day d: 4 pm New York, but 1 pm on the half days (the day
    after Thanksgiving, and Dec 24 / Jul 3 when they fall Monday-Thursday)."""
    half_day = ((d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29)
                or (d.month == 12 and d.day == 24 and d.weekday() <= 3)
                or (d.month == 7 and d.day == 3 and d.weekday() <= 3))
    return time(13, 0) if half_day else time(16, 0)


def ensure_us_market_open(market: Market, now_utc: datetime) -> None:
    """Stock MARKET orders only run in regular hours (9:30-16:00 New York, 13:00 on half days).
    Today counts as a trading day when Yahoo already shows a row for it (it doesn't on weekends
    and holidays)."""
    ny = now_utc.astimezone(NEW_YORK)
    today = pd.Timestamp(ny.date())
    close = us_close_time(ny.date())
    safe_end = min(US_SAFE_END, (datetime.combine(ny.date(), close) - timedelta(minutes=5)).time())
    hint = ("Run it between 9:35 am and 3:55 pm New York time: 17:35-23:55 Kuwait in winter, "
            "16:35-22:55 in summer, Monday to Friday.")
    if close < time(16, 0):
        hint += " Today is a half day: the market closes at 1 pm New York (21:00 Kuwait in winter)."
    if ny.weekday() >= 5 or not (US_SAFE_START <= ny.time() <= safe_end):
        raise StopLive(f"The US stock market isn't open now ({ny:%a %H:%M} New York). {hint}")
    if today not in market.raw_opens.index:
        raise StopLive(f"No US session today ({today.date()}, probably a holiday). {hint}")


def reconcile(ledger: dict, wallet_qty: dict) -> dict:
    """The bot's positions, never more than the wallet really holds."""
    out = {}
    for s, q in ledger.items():
        if q <= 0:
            continue
        w = wallet_qty.get(s)
        if w is not None and w < q * 0.999 - 1e-12:
            log.warning(f"{s}: the bot's record says {q:.8g} but the wallet holds {w:.8g}. Using {w:.8g} "
                        f"(sold by hand?).")
            q = w
        out[s] = q
    return out


def live_limits(cfg: dict) -> RiskLimits:
    """The risk guard's hard limits. AI+SPY mode (live.strategy: ai_spy) has its own most-in-one-symbol
    limit (ai_spy.max_position_pct: SPY or its one pick); every other limit, the kill switch
    included, is risk: in config.yaml, the same for every strategy."""
    risk = dict(cfg["risk"])
    if cfg["live"].get("strategy") == "ai_spy":
        risk["max_position_pct"] = float(cfg["ai_spy"]["max_position_pct"])
    return RiskLimits(**risk)


def rebalance_due(market: Market, last: str | None, day, every: int) -> bool:
    if not last:
        return True
    idx = market.closes.index
    return int(((idx > pd.Timestamp(last)) & (idx <= day)).sum()) >= every


# ----------------------------------------------------------------------------- one live cycle

def new_state(cap: float, day: str) -> dict:
    return {"version": 1, "cap": cap, "cash": cap, "positions": {}, "guard": None, "started": day,
            "last_decision_day": None, "last_rebalance_day": None, "open_orders": []}


def apply_fill(state: dict, f: Fill) -> None:
    pos = state["positions"]
    if f.side == "BUY":
        pos[f.symbol] = pos.get(f.symbol, 0.0) + f.qty
        state["cash"] -= f.value
    else:
        left = max(pos.get(f.symbol, 0.0) - f.qty, 0.0)
        # Crumbs left by rounding (Binance shows shares to 9 decimals, fills to 8: e.g. 0.000000004
        # of a share) can never be sold, and would take one of the strategy's slots: drop them.
        if f.price > 0 and left * f.price < 0.01:
            left = 0.0
        pos[f.symbol] = left
        state["cash"] += f.value


def add_pool(cfg: dict, market: Market, day) -> tuple[Market, Pool]:
    """The market plus the daily strategy's stock pool (data/universe/pool.json). The pool's prices
    are brought up to `day` first: a few minutes once a day, later runs that day reuse them."""
    from universe import with_pool
    try:
        wide, symbols, eligible = with_pool(market, day, log=log.info)
    except FileNotFoundError as e:
        raise StopLive(str(e)) from e
    return wide, Pool(symbols, eligible)


def intraday_guard(guard: RiskGuard, equity: float, state: dict, today: str, lim: RiskLimits, when) -> None:
    """The risk guard on the 2nd, 3rd... hourly check of a day: the kill switch counts every check,
    and falling 3% below the day's first value stops new buys for the rest of the day."""
    guard.peak_equity = equity if guard.peak_equity is None else max(guard.peak_equity, equity)
    if not guard.killed and equity <= guard.peak_equity * (1 - lim.max_drawdown_kill_pct):
        guard.killed = True
        guard._log(when, f"KILL SWITCH: {1 - equity / guard.peak_equity:.1%} below peak. Selling everything, "
                         f"trading stopped.")
    start = state.get("day_start_equity") or equity
    guard.buys_frozen = state.get("frozen_day") == today
    if not guard.buys_frozen and equity <= start * (1 - lim.daily_loss_limit_pct):
        guard.buys_frozen = True
        state["frozen_day"] = today
        guard._log(when, f"Down {equity / start - 1:.1%} since today's first check: no new buys for the rest of today.")


def market_closed_for_today(now_utc: datetime) -> bool:
    ny = now_utc.astimezone(NEW_YORK)
    end = min(US_SAFE_END, (datetime.combine(ny.date(), us_close_time(ny.date())) - timedelta(minutes=5)).time())
    return ny.weekday() >= 5 or ny.time() > end


def live_every_hour(cfg: dict, market: Market, pool, make_broker, prices_now, typed,
                    now_fn=lambda: datetime.now(timezone.utc), sleep=_time.sleep, folder: Path | None = None) -> int:
    """live_trade.bat with check_every_hour: show the plan, ask ONE typed confirmation, then check
    every hour until the market closes today, sending real orders without asking again.
    Closing the window stops it (orders already filled stay; state is saved after every fill)."""
    folder = folder or LIVE_DIR
    cap = float(cfg["live"]["capital_cap"])
    phrase = f"REAL ORDERS EVERY HOUR UP TO ${cap:,.0f}"
    try:
        plan = run_cycle(cfg, market, now_fn(), make_broker(), load_state(folder), execute=False, pool=pool,
                         live_prices=prices_now())
        print("\n" + plan["text"] + "\n")
    except StopLive as e:
        print(f"\n(No plan to show yet: {e})\n")
    print(f"This keeps running and checks EVERY HOUR until the US market closes today, sending REAL orders\n"
          f"(up to ${cap:,.2f} of your money) WITHOUT asking again. Leave this window open; close it to stop.")
    if not typed(phrase):
        print("Not confirmed. Nothing was sent.")
        return 2
    lock = folder / ".lock"
    with RunLock(lock, stale_after_s=75 * 60):
        while True:
            now = now_fn()
            ny = now.astimezone(NEW_YORK)
            if market_closed_for_today(now):
                log.info("The US market is closed for today. Done; start it again on the next trading day.")
                return 0
            if ny.time() < US_SAFE_START:
                wait = (datetime.combine(ny.date(), US_SAFE_START, tzinfo=NEW_YORK) - ny).total_seconds()
                log.info(f"Waiting {wait / 60:.0f} minutes for the market to open (9:35 New York) ...")
                sleep(wait + 5)
                continue
            try:
                res = run_cycle(cfg, market, now, make_broker(), load_state(folder), execute=True, confirm=None,
                                save=lambda st: save_state(folder, st), pool=pool, live_prices=prices_now())
                append_trades(folder, res["day"], res["fills"])
                log.info(res["text"])
                if res["fills"]:
                    log.info(f"{len(res['fills'])} order(s) filled. Trades: {folder / 'trades.csv'}")
            except StopLive as e:
                log.warning(f"Skipped this hour: {e}")
                if "No US session today" in str(e):
                    return 0
            except BinanceError as e:
                log.error(f"Binance refused: {e}. Stopped the hourly checks; state was saved after every fill.")
                return 1
            except Exception as e:                          # e.g. the internet dropped: try again next hour
                log.error(f"This hour's check failed ({e!r}); trying again next hour.")
            nxt = now + timedelta(hours=1)
            if market_closed_for_today(nxt):
                log.info("The market closes before the next check. Done for today.")
                return 0
            log.info(f"Next check at {nxt.astimezone(NEW_YORK):%H:%M} New York "
                     f"({nxt.astimezone(KUWAIT):%H:%M} Kuwait). Leave this window open.")
            os.utime(lock)                                  # still running: the lock stays fresh
            sleep(max((nxt - now_fn()).total_seconds(), 0))


def run_cycle(cfg: dict, market: Market, now_utc: datetime, broker, state: dict | None, execute: bool,
              confirm=None, save=None, check_hours: bool = True, pool: Pool | None = None,
              live_prices: dict | None = None) -> dict:
    """One live decision. execute=False only plans. confirm(plan_text) must return True before any
    real order. save(state) is called after every fill. Raises StopLive when a safety check fails.
    pool: the daily strategy's extra stocks (live.strategy: daily); their prices must be in `market`.
    live_prices (live.check_every_hour): each stock's price right now, used as today's price."""
    crypto, stocks = list(cfg["crypto"]), list(cfg["stocks"])
    lc, sc = cfg["live"], cfg["strategy"]
    daily = lc.get("strategy") == "daily"
    ai = lc.get("strategy") == "ai_spy"                   # the trade-picker AI (picker_live.py), once a day
    hourly = daily and bool(lc.get("check_every_hour"))
    core = stocks + crypto
    universe = core + ([s for s in pool.symbols if s not in core] if ((daily or ai) and pool is not None) else [])
    every = 1 if (daily or ai) else sc["rebalance_every"]
    cap = float(lc["capital_cap"])
    lim = live_limits(cfg)
    if not 0 < cap <= lim.max_order_value * lim.max_orders_per_day:
        raise StopLive(f"live.capital_cap must be a positive dollar amount (it is {cap}).")
    save = save or (lambda s: None)

    day = latest_finished_day(only(market, core), now_utc, bool(crypto))   # the pool can't hold it back
    if day is None:
        raise StopLive("No finished trading day in the price data.")
    dstr = str(day.date())
    state = state or new_state(cap, dstr)
    now_ny = now_utc.astimezone(NEW_YORK)
    today, slot = str(now_ny.date()), f"{now_ny:%Y-%m-%d %H}:00"
    if hourly and state.get("last_hour_slot") == slot:
        return {"status": "done", "day": dstr, "orders": [], "fills": [],
                "text": f"Already checked in this hour ({now_ny:%H}:00-{now_ny:%H}:59 New York). Next check next hour."}
    if not hourly and state.get("last_decision_day") == dstr:
        return {"status": "done", "day": dstr, "orders": [], "fills": [],
                "text": f"Already traded for the {dstr} session. Nothing to do until the next one closes."}
    if execute and check_hours and broker.has_stocks:
        ensure_us_market_open(market, now_utc)
    if state["cap"] != cap:
        log.warning(f"capital_cap changed from ${state['cap']:,.2f} to ${cap:,.2f}: the bot's cash changes by the difference.")
        state["cash"] += cap - state["cap"]
        state["cap"] = cap

    if execute and state.get("open_orders"):          # stock orders a previous run left unfinished
        still_open = []
        for o in state["open_orders"]:
            f = broker.check_order(o)
            if f.status in DONE:
                apply_fill(state, f)
                log.info(f"Earlier order {o['order_id']} ({o['side']} {o['symbol']}) finished: {f.status}.")
            else:
                still_open.append(o)
        state["open_orders"] = still_open
        save(state)
        if still_open:
            raise StopLive("A stock order from an earlier run is still open; trying again next run.")

    held_now = [s for s, q in state["positions"].items() if q > 0]
    snap = broker.snapshot(also=held_now)
    px_symbols = list(dict.fromkeys(universe + held_now))
    last_close = market.raw_closes.reindex(columns=px_symbols).loc[day]
    prices = pd.Series({s: snap.prices.get(s, np.nan) for s in px_symbols}, dtype=float)
    now_row = None
    if hourly:                                                          # every stock's price right now
        now_row = pd.Series({s: (live_prices or {}).get(s, snap.prices.get(s, np.nan)) for s in universe}, dtype=float)
        for c in crypto:
            now_row[c] = snap.prices.get(c, np.nan)
        if not now_row[[s for s in universe if s not in crypto]].notna().any():
            raise StopLive("No live stock prices from Yahoo for today's session yet (before 9:30 New York, "
                           "or Yahoo didn't answer). Nothing was sent; the next hourly check tries again.")
        prices = prices.fillna(now_row.reindex(prices.index))
    prices = prices.fillna(last_close)                                  # no live quote: last close
    positions = reconcile(state["positions"], snap.wallet_qty)
    unknown = [s for s, q in positions.items() if q > 0 and not np.isfinite(prices.get(s, np.nan))]
    if unknown:
        raise StopLive(f"No price for {', '.join(unknown)}, which the bot holds. Nothing was sent.")
    holdings = {s: q * prices[s] for s, q in positions.items()}
    equity = state["cash"] + sum(holdings.values())

    guard = RiskGuard(lim, crypto)
    if state.get("guard"):
        guard.load_state(state["guard"])
    n_events = len(guard.events)
    if hourly and state.get("guard_day") == today:
        intraday_guard(guard, equity, state, today, lim, day)
    else:
        guard.update_equity(day, equity)        # once a day: the daily-loss freeze and the kill switch
        if hourly:
            state.update(guard_day=today, day_start_equity=equity, frozen_day=today if guard.buys_frozen else None)
    rebalance = hourly or rebalance_due(market, state.get("last_rebalance_day"), day, every)
    reasons, ai_lines, ai_entries = {}, [], None
    if guard.killed:
        orders = guard.filter_orders(day, [Order(s, -q, prices[s]) for s, q in positions.items() if q > 0])
    elif rebalance:
        acct = Account(cash=state["cash"], positions=dict(positions))
        i = market.closes.index.get_loc(day)
        closes_hist = market.closes[universe].iloc[: i + 1]
        llm_row = None
        if hourly:      # past closes (split-adjusted, like the research) + the price right now as "today"
            past = market.raw_closes[universe].iloc[max(i - 300, 0): i + 1]
            closes_hist = pd.concat([past, now_row.to_frame(pd.Timestamp(today)).T])
            strategy = make_daily_strategy(cfg, pool.eligible.loc[:day] if pool is not None else None)
        elif daily:
            strategy = make_daily_strategy(cfg, pool.eligible if pool is not None else None)
        elif ai:
            import picker_live
            try:
                forecasts, info = picker_live.forecasts_for(cfg, day, log=log.info)
            except picker_live.NotReady as e:
                raise StopLive(str(e)) from e
            strategy = picker_live.make_strategy(cfg, market.closes.index, day, forecasts,
                                                 state.get("ai_entry") or {}, equity, universe)
        else:
            strategy = make_strategy(cfg, llama=lc.get("strategy") == "llama")
            if lc.get("strategy") == "llama":
                from llm import daily_llm_scores
                llm_row = daily_llm_scores(pd.DatetimeIndex([day]), universe, cfg["llm"]["news_window_days"]).loc[day]
        orders = decide_orders(acct, guard, strategy, set(crypto), day, closes_hist,
                               prices, equity, sc["min_trade_pct"], llm_row)
        if daily:
            reasons = {o.symbol: strategy.reason(closes_hist, o.symbol, o.is_buy)
                       for o in orders if o.symbol in closes_hist.columns}
        elif ai:
            reasons = picker_live.reasons(strategy, forecasts, orders)
            ai_lines = picker_live.summary(info, forecasts, strategy)
            ai_entries = picker_live.entries_after(strategy)
    else:
        orders = []
    if not broker.has_stocks:                                         # testnet: crypto only
        orders = [o for o in orders if o.symbol in crypto]
    need = [o.symbol for o in orders if o.symbol not in snap.prices]  # e.g. a pool stock bought today
    if need and hasattr(broker, "quotes"):
        snap.prices.update(broker.quotes(need))

    lines = [f"Decision day {dstr} (US close).  Bot equity ${equity:,.2f} = cash ${state['cash']:,.2f} + "
             f"holdings ${sum(holdings.values()):,.2f}   (cap ${cap:,.2f})"]
    if daily:
        n_stocks = len(universe) - len(crypto)
        may = (pool.eligible.loc[day].reindex(universe).fillna(False).astype(bool).sum()
               if pool is not None else len(universe))
        lines.append(f"  Daily strategy: looked at {n_stocks} stocks and {len(crypto)} crypto; {int(may)} of them "
                     f"may be bought ($1+ and $10 million+ traded a day).")
    lines += ai_lines
    if hourly:
        priced = int(now_row.notna().sum())
        lines.append(f"  Every-hour check at {now_ny:%H:%M} New York: {priced} of {len(universe)} have a price "
                     f"from today's session (the rest can't be bought this hour).")
    lines += [f"  holds {s}: {q:.8g} = ${holdings[s]:,.2f}" for s, q in positions.items() if q > 0]
    lines += [f"  RISK GUARD: {m}" for _, m in guard.events[n_events:]]
    if not rebalance and not guard.killed:
        lines.append("  Not a rebalance day (weekly): no orders.")
    for o in orders:
        lines.append(f"  {'BUY ' if o.is_buy else 'SELL'} {o.symbol:8s} ${o.value:>9,.2f}  "
                     f"(at about {snap.prices.get(o.symbol, o.ref_price):,.4f})")
        if o.symbol in reasons:
            lines.append(f"             why: {reasons[o.symbol]}")
    if rebalance and not orders and not guard.killed:
        lines.append("  No stock in an uptrend fell enough to buy, and nothing held has bounced yet: no orders."
                     if daily else "  No forecast clears the bar and no pick has reached its days yet: no orders."
                     if ai else "  Rebalance day, but nothing needs to change.")
    text = "\n".join(lines)
    result = {"status": "plan", "day": dstr, "orders": orders, "fills": [], "text": text, "equity": equity}
    if not execute:
        return result

    if orders and confirm is not None and not confirm(text):
        raise StopLive("Not confirmed. Nothing was sent.")
    state["guard"] = guard.state()
    state["positions"] = positions
    if ai_entries is not None:           # saved before the orders go out: state is saved after every fill
        state["ai_entry"] = ai_entries
    counted = state.get("orders_today") or {}
    already = counted.get("n", 0) if counted.get("day") == today else 0     # the 10-a-day limit is per DAY
    fills = execute_orders(orders, broker, snap, state, cap, lim, set(crypto), save, already_sent=already)
    if ai_entries is not None:           # forget picks that were sold or never filled
        state["ai_entry"] = {s: d for s, d in ai_entries.items() if state["positions"].get(s, 0.0) > 0}
    state["orders_today"] = {"day": today, "n": already + len(fills)}
    state["last_decision_day"] = dstr
    if hourly:
        state["last_hour_slot"] = slot
    if rebalance and not guard.killed:
        state["last_rebalance_day"] = dstr
    save(state)
    result.update(status="traded", fills=fills)
    return result


DONE = ("FILLED", "CANCELED", "EXPIRED", "REJECTED")


def execute_orders(orders: list[Order], broker, snap: Snapshot, state: dict, cap: float,
                   lim: RiskLimits, crypto: set, save, already_sent: int = 0) -> list[Fill]:
    """Send the orders: sells first, then buys. Every hard rule is checked again here.
    already_sent: orders sent earlier today (hourly checks), counted toward the daily limit."""
    fills, sent = [], already_sent
    sells = [o for o in orders if not o.is_buy]
    buys = [o for o in orders if o.is_buy]

    def record(f: Fill) -> None:
        if f.status not in DONE:        # still open: count it only once it finishes (next run checks it)
            state["open_orders"].append({"symbol": f.symbol, "side": f.side, "order_id": f.order_id})
            save(state)
            raise StopLive(f"{f.side} {f.symbol} order {f.order_id} is still {f.status}; the next run checks it.")
        apply_fill(state, f)
        fills.append(f)
        save(state)
        log.info(f"    {f.side} {f.symbol}: {f.status}, {f.qty:.8g} for ${f.value:,.2f} (fee ${f.fee:.2f}), order {f.order_id}")

    def allowed(o: Order) -> bool:
        if sent >= lim.max_orders_per_day:
            log.warning(f"    Skipped {o.symbol}: already {sent} orders today (the limit).")
            return False
        if o.symbol not in snap.prices or not broker.can_trade(o.symbol, "BUY" if o.is_buy else "SELL"):
            log.warning(f"    Skipped {o.symbol}: not tradable on Binance right now.")
            return False
        return True

    def send(place, o: Order) -> Fill | None:
        try:
            return place()
        except BinanceError as e:
            if e.code in ORDER_REJECTED:
                log.warning(f"    Binance refused the {o.symbol} order ({e.code}: {e.msg}). Skipped it; the others go on.")
                return None
            raise

    round_qty = getattr(broker, "round_qty", lambda s, q, up=False: q)
    for o in sells:
        if not allowed(o):
            continue
        price = snap.prices[o.symbol]
        own = state["positions"].get(o.symbol, 0.0)                           # only what the bot owns...
        if snap.wallet_qty.get(o.symbol) is not None:
            own = min(own, snap.wallet_qty[o.symbol])                        # ...and the wallet really holds
        qty = round_qty(o.symbol, min(-o.qty, own, lim.max_order_value / price))
        minimum = broker.min_notional(o.symbol) * MIN_MARGIN
        if qty * price < minimum:
            # Rounded to Binance's step it's under the minimum order: sell a little more, if the bot owns it.
            bigger = round_qty(o.symbol, minimum / price, up=True)
            if bigger > own + 1e-12:
                log.warning(f"    Skipped selling {o.symbol}: ${qty * price:.2f} is under Binance's "
                            f"${broker.min_notional(o.symbol):.2f} minimum, and the bot owns too little to round up.")
                continue
            qty = bigger
        f = send(lambda: broker.sell(o.symbol, qty), o)
        if f is not None:
            record(f)
            sent += 1

    if buys and sells:          # proceeds may not be spendable at once: read the real balances again
        fresh = broker.snapshot()
        snap.spot_cash, snap.funding_cash = fresh.spot_cash, fresh.funding_cash
        snap.stock_spot_cash = fresh.stock_spot_cash
    own_stock_coin = snap.stock_spot_cash is not None     # stocks pay in another coin than crypto (USDC vs USDT)
    for o in buys:
        if not allowed(o):
            continue
        held = sum(q * snap.prices.get(s, 0.0) for s, q in state["positions"].items() if q > 0)
        stock_spot = snap.stock_spot_cash if own_stock_coin else snap.spot_cash
        wallet_cash = snap.spot_cash if o.symbol in crypto else max(stock_spot, snap.funding_cash)
        usd = min(o.value, lim.max_order_value, cap - held, state["cash"], wallet_cash)
        if usd < o.value - 0.01:
            log.info(f"    {o.symbol}: buy cut from ${o.value:,.2f} to ${max(usd, 0):,.2f} (cap, cash or wallet).")
        if usd < broker.min_notional(o.symbol) * MIN_MARGIN:
            coin = getattr(broker, "cash_asset" if o.symbol in crypto else "stock_cash", "cash")
            log.warning(f"    Skipped buying {o.symbol}: ${max(usd, 0):.2f} is too close to or under Binance's "
                        f"${broker.min_notional(o.symbol):.2f} minimum order (your wallet has {wallet_cash:,.2f} "
                        f"{coin} for it).")
            continue
        from_funding = o.symbol not in crypto and snap.funding_cash >= usd
        f = send(lambda: broker.buy(o.symbol, usd, snap), o)
        if f is None:
            continue
        if from_funding:
            snap.funding_cash -= f.value
        elif o.symbol not in crypto and own_stock_coin:
            snap.stock_spot_cash -= f.value
        else:
            snap.spot_cash -= f.value
        record(f)
        sent += 1
    return fills


# ----------------------------------------------------------------------------- files and modes

def state_dir(testnet: bool) -> Path:
    return LIVE_DIR / "testnet" if testnet else LIVE_DIR


def load_state(folder: Path) -> dict | None:
    p = folder / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_state(folder: Path, state: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(folder / "state.json", json.dumps(state, indent=2, default=float))


def append_trades(folder: Path, day: str, fills: list[Fill]) -> None:
    if not fills:
        return
    path = folder / "trades.csv"
    new = pd.DataFrame([{"time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                         "decision_day": day, **f.__dict__} for f in fills])
    old = pd.read_csv(path) if path.exists() else None
    out = new if old is None else pd.concat([old, new], ignore_index=True)
    _write_atomic(path, out.to_csv(index=False, lineterminator="\n"))


def make_client(env: dict, testnet: bool, folder: Path) -> BinanceClient:
    prefix = "BINANCE_TESTNET_" if testnet else "BINANCE_"
    client = BinanceClient(env.get(prefix + "API_KEY"), env.get(prefix + "API_SECRET"),
                           SPOT_TESTNET if testnet else MAINNET, log_file=folder / "binance_api.jsonl")
    client.sync_time()
    return client


def confirm_by_typing(phrase: str):
    def ask(plan: str) -> bool:
        print("\n" + plan + "\n")
        if not sys.stdin or not sys.stdin.isatty():
            print("No keyboard to confirm with: nothing sent. (Scheduled runs need --arm first.)")
            return False
        print(f"These are REAL orders with your money. To send them, type exactly:  {phrase}")
        return input("> ").strip() == phrase
    return ask


def type_to_confirm(phrase: str) -> bool:
    if not sys.stdin or not sys.stdin.isatty():
        print("No keyboard to confirm with: nothing sent.")
        return False
    print(f"To start, type exactly:  {phrase}")
    return input("> ").strip() == phrase


def cmd_check(cfg: dict, env: dict) -> int:
    client = make_client(env, False, LIVE_DIR)
    if not client.has_keys:
        print("No BINANCE_API_KEY / BINANCE_API_SECRET in .env (copy .env.example to .env and fill them in).")
        return 2
    r = client.api_restrictions()
    print("API key permissions:")
    for k in ("enableReading", "enableSpotAndMarginTrading", *FORBIDDEN_KEY_PERMISSIONS, "ipRestrict"):
        if k in r:
            print(f"  {k:30s} {r[k]}")
    problems = check_api_key(client, need_trading=False)
    print("  -> " + ("OK for the bot." if not problems else "PROBLEMS: " + "; ".join(problems)))
    if not r.get("enableSpotAndMarginTrading"):
        print("  (This key can't trade: right for the read-only test. Live trading needs trading enabled.)")
    spot, funding = client.spot_balances(), client.funding_balances()
    print("\nSpot wallet (non-zero):   " + (", ".join(f"{a} {v:g}" for a, v in sorted(spot.items())) or "empty"))
    print("Funding wallet (non-zero): " + (", ".join(f"{a} {v:g}" for a, v in sorted(funding.items())) or "empty"))
    stocks_seen = sorted(a for a in {**spot, **funding} if a.startswith("EQ_"))
    print("Stock holdings visible: " + (", ".join(stocks_seen) or "none"))
    cash = cfg["live"]["cash_asset"]
    stock_cash = cfg["live"].get("stock_cash_asset") or cash
    print(f"\nCash for crypto ({cash}): spot {spot.get(cash, 0):g}.   Cash for stocks ({stock_cash}): "
          f"spot {spot.get(stock_cash, 0):g} + funding {funding.get(stock_cash, 0):g}.   "
          f"The bot is capped at ${float(cfg['live']['capital_cap']):,.2f}.")
    return 0 if not problems else 2


def cmd_testnet_round_trip(cfg: dict, env: dict, usd: float = 15.0) -> int:
    """Buy then sell a little of each crypto symbol on the spot TESTNET (fake money), through the
    same order code the live bot uses, and check that the fills come back right."""
    folder = state_dir(True)
    client = make_client(env, True, folder)
    if not client.has_keys:
        print("No BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_API_SECRET in .env "
              "(make free test keys at https://testnet.binance.vision).")
        return 2
    broker = BinanceBroker(client, cfg, testnet=True)
    snap = broker.snapshot()
    print(f"Testnet {broker.cash_asset}: {snap.spot_cash:,.2f} (fake money)")
    ok = True
    for sym in broker.crypto:
        b = broker.buy(sym, usd, snap)
        print(f"  BUY  {sym}: {b.status}, got {b.qty:.8f} for ${b.value:.2f} (fee ${b.fee:.4f}) at {b.price:,.2f}")
        s = broker.sell(sym, b.qty)
        print(f"  SELL {sym}: {s.status}, sold {s.qty:.8f} for ${s.value:.2f} (fee ${s.fee:.4f}) at {s.price:,.2f}")
        ok &= b.status == "FILLED" and s.status == "FILLED" and abs(s.qty - b.qty) <= b.qty * 0.01
    print("Testnet round trip " + ("OK: orders, fills and fees parse correctly." if ok else "had PROBLEMS (see above)."))
    print(f"Every request and response: {folder / 'binance_api.jsonl'}")
    return 0 if ok else 2


def cmd_arm(cfg: dict) -> int:
    cap = float(cfg["live"]["capital_cap"])
    phrase = f"ARM LIVE TRADING UP TO ${cap:,.0f}"
    print(f"Arming lets scheduled runs (live_trade.py --live --scheduled) send REAL orders without asking,\n"
          f"up to ${cap:,.2f} of your money. Disarm any time with: python live_trade.py --disarm")
    print(f"To arm, type exactly:  {phrase}")
    if not sys.stdin.isatty() or input("> ").strip() != phrase:
        print("Not armed.")
        return 2
    LIVE_DIR.mkdir(exist_ok=True)
    _write_atomic(LIVE_DIR / "armed.json", json.dumps({"capital_cap": cap, "armed_at_utc": datetime.now(timezone.utc).isoformat()}))
    print("Armed.")
    return 0


def is_armed(cfg: dict) -> bool:
    p = LIVE_DIR / "armed.json"
    return p.exists() and json.loads(p.read_text())["capital_cap"] == float(cfg["live"]["capital_cap"])


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep until the run is over. A PC the schedule woke up goes back to
    sleep after about 2 minutes without keyboard or mouse, which could cut a run off mid-orders."""
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def setup_logging(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = RotatingFileHandler(folder / "live_trade.log", maxBytes=2_000_000, backupCount=10, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(fh)
    if sys.stdout is not None:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(ch)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live trading with your Binance account (dry run by default).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="read-only test: key permissions and balances")
    mode.add_argument("--testnet", action="store_true", help="buy/sell a little crypto on the spot testnet")
    mode.add_argument("--live", action="store_true", help="REAL orders (asks for a typed confirmation)")
    mode.add_argument("--arm", action="store_true", help="allow scheduled --live --scheduled runs")
    mode.add_argument("--disarm", action="store_true")
    ap.add_argument("--scheduled", action="store_true", help="with --live: no typing (needs --arm first)")
    ap.add_argument("--strategy", choices=["daily", "ai_spy", "baseline", "llama"],
                    help="DRY RUN only: show what this strategy would do now (config.yaml is not changed)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    env = load_env(ENV_FILE)
    setup_logging(LIVE_DIR)
    if args.strategy:
        if args.live or args.arm or args.disarm or args.check or args.testnet:
            log.warning("--strategy only works for a dry run. To trade with a strategy, set live.strategy in "
                        "config.yaml yourself.")
            return 2
        cfg["live"]["strategy"] = args.strategy

    if args.disarm:
        (LIVE_DIR / "armed.json").unlink(missing_ok=True)
        log.info("Disarmed: scheduled runs can no longer send real orders.")
        return 0
    if args.arm:
        return cmd_arm(cfg)
    try:
        keep_awake(True)
        if args.check:
            return cmd_check(cfg, env)
        if args.testnet:
            return cmd_testnet_round_trip(cfg, env)

        stocks, crypto, bench = cfg["stocks"], cfg["crypto"], cfg["benchmark"]
        daily = cfg["live"].get("strategy") == "daily"
        ai = cfg["live"].get("strategy") == "ai_spy"          # needs the stock pool too
        log.info(f"===== Live trader: {'LIVE' if args.live else 'DRY RUN (nothing is sent)'}, "
                 f"{cfg['live'].get('strategy')} strategy =====")
        client = make_client(env, False, LIVE_DIR)
        if args.live:                                    # every check that needs no prices comes first
            if args.scheduled and not is_armed(cfg):
                raise StopLive("Scheduled live run, but live trading is not armed (python live_trade.py --arm).")
            if not client.has_keys:
                raise StopLive("No BINANCE_API_KEY / BINANCE_API_SECRET in .env.")
            problems = check_api_key(client, need_trading=True)
            if problems:
                raise StopLive("API key not safe to trade with: " + "; ".join(problems))
        market = load_market(stocks + ([bench] if bench not in stocks else []), crypto, cfg["start_date"], refresh=True)
        now = datetime.now(timezone.utc)
        pool = None
        if ai or (daily and cfg.get("daily", {}).get("wide_universe", True)):
            day = latest_finished_day(market, now, bool(crypto))
            if day is not None:
                market, pool = add_pool(cfg, market, day)
        extra = pool.symbols if pool is not None else ()
        hourly = daily and bool(cfg["live"].get("check_every_hour"))

        def prices_now():
            if not hourly:
                return None
            from universe import live_prices
            return live_prices(list(stocks) + [s for s in extra if s not in stocks], datetime.now(timezone.utc),
                               log=log.warning)

        state = load_state(LIVE_DIR)
        if not args.live:
            day = latest_finished_day(only(market, stocks + crypto), now, bool(crypto))
            broker = (BinanceBroker(client, cfg, extra_stocks=extra) if client.has_keys
                      else OfflineBroker(market, day, (state or {}).get("positions", {})))
            res = run_cycle(cfg, market, now, broker, state, execute=False, pool=pool, live_prices=prices_now())
            log.info(res["text"] + "\n(Dry run: nothing was sent. Real orders need --live.)")
            return 0

        cap = float(cfg["live"]["capital_cap"])
        if hourly and not args.scheduled:
            return live_every_hour(cfg, market, pool, lambda: BinanceBroker(client, cfg, extra_stocks=extra),
                                   prices_now, type_to_confirm)
        confirm = None if args.scheduled else confirm_by_typing(f"REAL ORDERS UP TO ${cap:,.0f}")
        with RunLock(LIVE_DIR / ".lock"):
            res = run_cycle(cfg, market, now, BinanceBroker(client, cfg, extra_stocks=extra), state, execute=True,
                            confirm=confirm, save=lambda s: save_state(LIVE_DIR, s), pool=pool,
                            live_prices=prices_now())
            append_trades(LIVE_DIR, res["day"], res["fills"])
        log.info(res["text"])
        if res["status"] == "traded":
            log.info(f"Done: {len(res['fills'])} order(s) filled. Trades: {LIVE_DIR / 'trades.csv'}")
        return 0
    except StopLive as e:
        log.warning(f"STOPPED: {e}")
        return 2
    except AlreadyRunning as e:
        log.warning(str(e))
        return 3
    except BinanceError as e:
        hint = (" Sign the US stock trading disclaimer in the Binance app first." if e.code == 486410 else "")
        log.error(f"Binance refused: {e}.{hint} State was saved after every filled order.")
        return 1
    finally:
        keep_awake(False)


if __name__ == "__main__":
    sys.exit(main())
