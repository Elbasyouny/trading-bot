"""Paper trading: fake accounts, real prices. Run once a day (schedule_daily.bat sets that up).

  python paper_trade.py                 download prices, process every finished trading day since the last run
  python paper_trade.py --status        show the accounts at a glance (no downloads)
  python paper_trade.py --rearm NAME    restart an account after its kill switch fired

Accounts, each in paper/<name>/ (state.json, trades.csv, equity.csv):
  baseline   the strategy + the risk guard
  llama      the same, plus Llama news scores weighted by llm.weight in config.yaml
  daily      the daily strategy (buy the dip in an uptrend, sell the bounce) on the config symbols
             plus the ~500-stock pool (data/universe/pool.json), deciding every trading day

Each run:
  1. Downloads fresh prices (stocks: Yahoo Finance, crypto: Binance). For the llama account it
     also saves fresh headlines (news.py) and scores the new ones with Llama (llm.py). If Ollama
     isn't running, that is logged and the llama account continues without Llama scores.
  2. Finds every trading day since the last run that is completely over: the US session has
     closed (4:15 pm New York time, so summer and winter time are handled) and that day's
     crypto candle has closed (midnight UTC). Today's session is never processed before it ends.
  3. Feeds those days, oldest first, through engine.step_day, exactly like the backtest:
     yesterday's orders fill at today's open, the account is valued at the close, and on
     rebalance days the next orders are decided. Days missed while the PC was off are caught
     up this way. The very first run only decides orders on the latest finished day.
  4. Saves state.json, adds rows to trades.csv and equity.csv, and prints a summary.

Real-world details the backtest doesn't need:
  - Orders fill at real traded prices (adjusted for splits only). The strategy's signals use
    the same split-and-dividend adjusted prices as the backtest.
  - Dividends are paid into the account as cash, minus US withholding tax.
  - Stock splits: share counts are converted when Yahoo's price units change (e.g. 10-for-1).
  - A one-day price move too big to be real stops the run instead of trading on bad data.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time as _time
from datetime import datetime, time, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

from data import Market, load_market, only
from engine import Account, Costs, step_day
from risk import RiskGuard, RiskLimits
from strategy import DipBuyStrategy, TrendMomentumStrategy

ROOT = Path(__file__).resolve().parent
PAPER_DIR = ROOT / "paper"
NEW_YORK = ZoneInfo("America/New_York")
US_SESSION_DONE = time(16, 15)                   # 4:15 pm New York: session over, prices final
MAX_DAILY_MOVE = {"stock": 0.5, "crypto": 0.7}   # a bigger move in one day is treated as bad data
TRADE_COLUMNS = ["date", "symbol", "side", "qty", "price", "value", "fee"]
EQUITY_COLUMNS = ["date", "equity", "cash", "invested_pct", "buy_and_hold", "killed"]

log = logging.getLogger("paper")


class DataProblem(Exception):
    """The downloaded data looks wrong. Nothing is traded on it; the run stops so you can check."""


class AlreadyRunning(Exception):
    pass


# ----------------------------------------------------------------------------- which days to process

def session_complete(day, now_utc: datetime, has_crypto: bool) -> bool:
    """True once trading day `day` is completely over:
    - the US session has closed: 4:15 pm New York time (zoneinfo handles summer/winter time), and
    - if we trade crypto, that day's Binance daily candle has closed: midnight UTC after `day`."""
    d = pd.Timestamp(day).date()
    if now_utc < datetime.combine(d, US_SESSION_DONE, tzinfo=NEW_YORK):
        return False
    if has_crypto and now_utc < datetime.combine(d + timedelta(days=1), time(0, 0), tzinfo=timezone.utc):
        return False
    return True


def _missing_prices(market: Market, d) -> list[str]:
    return [s for s in market.raw_closes.columns
            if not (np.isfinite(market.raw_opens.at[d, s]) and np.isfinite(market.raw_closes.at[d, s]))]


def finished_days(market: Market, after: str, now_utc: datetime, has_crypto: bool) -> list[pd.Timestamp]:
    """Trading days after `after` that are completely over and have every price, oldest first.
    Stops at the first day with a missing price (not published yet); the next run picks it up."""
    days = market.closes.index
    out = []
    for d in days[days > pd.Timestamp(after)]:
        if not session_complete(d, now_utc, has_crypto):
            break
        missing = _missing_prices(market, d)
        if missing:
            log.warning(f"{d.date()}: no price yet for {', '.join(missing)}. Will try again next run.")
            break
        out.append(d)
    return out


def latest_finished_day(market: Market, now_utc: datetime, has_crypto: bool) -> pd.Timestamp | None:
    """For the very first run: the most recent finished trading day that has every price."""
    days = market.closes.index
    days = days[days <= pd.Timestamp(now_utc.date())]    # a later day can't be finished yet
    for d in reversed(days[-10:]):
        if session_complete(d, now_utc, has_crypto) and not _missing_prices(market, d):
            return d
    return None


def check_prices(market: Market, day, crypto: set) -> None:
    """Raise DataProblem if an open or close on `day` is too far from the previous close to be real
    (a bad data point, or a stock split Yahoo has only half applied). Trading on it could fire
    the kill switch for nothing."""
    i = market.raw_closes.index.get_loc(day)
    if i == 0:
        return
    prev = market.raw_closes.iloc[:i].ffill().iloc[-1]
    problems = []
    for label, row in (("open", market.raw_opens.loc[day]), ("close", market.raw_closes.loc[day])):
        for s, px in row.items():
            move = px / prev.get(s, np.nan) - 1
            if np.isfinite(move) and abs(move) > MAX_DAILY_MOVE["crypto" if s in crypto else "stock"]:
                problems.append(f"{s} {label} {move:+.0%} from the previous close")
    if problems:
        raise DataProblem(f"{pd.Timestamp(day).date()}: price moves too big to trust: {'; '.join(problems)}.")


# ----------------------------------------------------------------------------- splits and dividends

def rebase_for_splits(accounts: list[Account], basis: dict, market: Market, last_date: str) -> list[str]:
    """Share counts are saved in the price units of the previous run. After a stock split, Yahoo
    shows ALL past prices in the new units (10x smaller after a 10-for-1 split). So compare the
    close of `last_date` saved by the previous run with today's download of the same day. If it
    changed, convert holdings and waiting orders by that ratio so the account's value doesn't jump.
    Raises DataProblem if the price changed and no recent split explains it."""
    day = pd.Timestamp(last_date)
    if day not in market.raw_closes.index:
        raise DataProblem(f"{last_date} (the last day processed) is missing from the new download.")
    notes = []
    for sym, old_px in basis.items():
        new_px = market.raw_closes.at[day, sym] if sym in market.raw_closes.columns else np.nan
        if not (np.isfinite(new_px) and new_px > 0 and old_px > 0):
            continue
        ratio = old_px / new_px                       # e.g. 10 after a 10-for-1 split
        if abs(ratio - 1) < 0.01:                     # a tiny data revision, not a split
            continue
        recent = market.splits[sym][market.splits.index > day - pd.Timedelta(days=10)]
        recent = [float(r) for r in recent if r > 0]
        candidates = recent + ([float(np.prod(recent))] if len(recent) > 1 else [])
        match = [c for c in candidates if abs(ratio / c - 1) < 0.02]
        if not match:
            raise DataProblem(f"{sym}: the {last_date} close was {old_px:.4f} in the last run but is "
                              f"{new_px:.4f} now (x{ratio:.4f}), and no recent stock split explains it.")
        ratio = match[0]
        for acct in accounts:
            if acct.positions.get(sym):
                acct.positions[sym] *= ratio
            acct.pending = [[s, q * ratio, r / ratio] if s == sym else [s, q, r] for s, q, r in acct.pending]
        notes.append(f"{sym} split {ratio:g}-for-1: share counts converted to the new units.")
    return notes


def credit_dividends(acct: Account, market: Market, day, withholding_pct: float) -> list[dict]:
    """Pay dividends into the account for shares held going into `day` (the ex-dividend date)."""
    rows = []
    divs = market.dividends.loc[day]
    for sym, qty in list(acct.positions.items()):
        per_share = divs.get(sym, 0.0)
        if qty > 0 and np.isfinite(per_share) and per_share > 0:
            gross = qty * per_share
            tax = gross * withholding_pct / 100
            acct.cash += gross - tax
            rows.append({"date": pd.Timestamp(day), "symbol": sym, "side": "DIVIDEND", "qty": qty,
                         "price": per_share, "value": gross - tax, "fee": tax})
    return rows


# ----------------------------------------------------------------------------- files

def _write_atomic(path: Path, text: str) -> None:
    """Write a temporary file, then rename it: a crash or power cut never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_state(folder: Path) -> dict | None:
    path = folder / "state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_state(folder: Path, state: dict) -> None:
    _write_atomic(folder / "state.json", json.dumps(state, indent=2, default=float))


def append_csv(path: Path, rows: list[dict], columns: list[str], keep_until: str | None) -> None:
    """Add rows to a CSV file. Rows dated after `keep_until` (the last day the saved state knows
    about) were left by a run that crashed before saving its state, so they are dropped first."""
    old = pd.read_csv(path, dtype={"date": str}) if path.exists() else pd.DataFrame(columns=columns)
    old = old[old["date"] <= keep_until] if keep_until else old.iloc[0:0]
    new = pd.DataFrame(rows, columns=columns)
    if not new.empty:
        new["date"] = pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d")
    out = new if old.empty else old if new.empty else pd.concat([old, new], ignore_index=True)
    _write_atomic(path, out.to_csv(index=False, lineterminator="\n"))   # text mode adds the \r on Windows


class RunLock:
    """Stops two runs (say, the scheduled one and one you start by hand) changing the accounts at once."""

    def __init__(self, path: Path, stale_after_s: float = 3 * 3600):
        self.path, self.stale_after_s = path, stale_after_s

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"pid {os.getpid()} started {datetime.now():%Y-%m-%d %H:%M:%S}".encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    age = _time.time() - self.path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age < self.stale_after_s:
                    raise AlreadyRunning(f"Another paper trading run started {age / 60:.0f} minutes ago. "
                                         f"If you're sure none is running, delete {self.path}.")
                self.path.unlink(missing_ok=True)    # left behind by a run that crashed long ago
        raise AlreadyRunning(f"Couldn't take the lock file {self.path}.")

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- one account

def account_names(cfg: dict) -> list[str]:
    return (["baseline"] + (["llama"] if cfg["paper"].get("run_llama_account") else [])
            + (["daily"] if cfg["paper"].get("run_daily_account") else []))


def make_strategy(cfg: dict, llama: bool) -> TrendMomentumStrategy:
    sc = cfg["strategy"]
    weight = cfg["llm"]["weight"] if llama else sc["llm_weight"]
    return TrendMomentumStrategy(sc["fast_ma"], sc["slow_ma"], sc["momentum_lookback"], sc["vol_lookback"], weight)


def make_daily_strategy(cfg: dict, eligible: pd.DataFrame | None = None) -> DipBuyStrategy:
    d = cfg["daily"]
    return DipBuyStrategy(d["trend_ma"], d["exit_ma"], d["rsi_days"], d["rsi_buy"], d["slots"], d["invested"],
                          eligible)


def no_llama_scores(days: list, symbols: list[str]) -> None:
    return None                       # the strategy then ignores Llama: the llama account trades like baseline


def prepare_llama(cfg: dict, news_days: int):
    """For the llama account: save fresh headlines (news.py), score the new ones with Llama through
    Ollama (llm.py), and return a function that gives one score per symbol per trading day.
    Nothing here may stop the run: each failure is logged and skipped. If Ollama isn't ready, the
    llama account continues without Llama scores for these days (it trades like baseline)."""
    from llm import daily_llm_scores, ollama_status, score_new_headlines
    from news import update_news

    lc = cfg["llm"]
    try:
        n = update_news(cfg["stocks"] + cfg["crypto"], cfg["names"], cfg["crypto"], log=log.warning,
                        days=news_days)
        log.info(f"News: {n} new headlines saved (Google News: last {news_days} days, plus Yahoo).")
    except Exception as e:
        log.warning(f"News: collecting headlines failed ({e}); using the ones already saved.")

    ready, msg = ollama_status(lc["model"])
    if not ready:
        log.warning(f"Llama: {msg} The llama account continues WITHOUT Llama scores "
                    f"(it trades like baseline) until Llama is back.")
        return no_llama_scores
    try:
        t0 = _time.time()
        n = score_new_headlines(cfg["names"], lc["model"], lc["max_new_headlines_per_run"], log=log.info)
        secs = _time.time() - t0
        log.info(f"Llama: scored {n} new headlines with {lc['model']} in {secs:.0f} s"
                 + (f" ({secs / n:.2f} s each)." if n else "."))
    except Exception as e:
        log.warning(f"Llama: scoring failed ({e}). The llama account continues WITHOUT Llama scores.")
        return no_llama_scores

    def scores(days: list, symbols: list[str]) -> pd.DataFrame:
        return daily_llm_scores(pd.DatetimeIndex(days), symbols, lc["news_window_days"])
    return scores


def _news_days(folder: Path, now_utc: datetime) -> int:
    """How many days of Google News to ask for: 2 normally, more after the PC was off (max 7)."""
    state = load_state(folder)
    if state is None or not state["account"].get("last_date"):
        return 2
    gap = (now_utc.date() - pd.Timestamp(state["account"]["last_date"]).date()).days
    return int(min(max(gap, 2), 7))


def _fmt_trade(t: dict) -> str:
    if t["side"] == "DIVIDEND":
        return f"    DIVIDEND {t['symbol']}: ${t['value']:,.2f} after ${t['fee']:,.2f} tax"
    return (f"    {t['side']:4s} {t['qty']:.6g} {t['symbol']} @ {t['price']:,.4f} = ${t['value']:,.2f}"
            + (f" (fee ${t['fee']:.2f})" if t["fee"] else ""))


def process_account(name: str, cfg: dict, market: Market, now_utc: datetime, folder: Path,
                    llama_scores=None, pool=None) -> None:
    """Bring one account up to date. Raises DataProblem (after saving the good days) if the data
    for some day looks wrong. pool (daily account only): (extra stock symbols in `market`, may-buy table)."""
    stocks, crypto, bench_sym = cfg["stocks"], cfg["crypto"], cfg["benchmark"]
    daily = name == "daily"
    extra, eligible = pool if (daily and pool is not None) else ([], None)
    universe = stocks + crypto + [s for s in extra if s not in stocks + crypto]
    pc, sc = cfg["paper"], cfg["strategy"]
    every = 1 if daily else sc["rebalance_every"]
    folder.mkdir(parents=True, exist_ok=True)
    strategy = make_daily_strategy(cfg, eligible) if daily else make_strategy(cfg, llama=(name == "llama"))
    # Which days are finished, and bad-data checks, use the config symbols (and what the account
    # holds): one of the ~500 pool stocks missing a price must not hold the account back.
    days_market = only(market, [s for s in market.closes.columns if s not in extra])
    guard = RiskGuard(RiskLimits(**cfg["risk"]), crypto)
    costs = Costs(**cfg["costs"])
    state = load_state(folder)

    if state is None:
        first = latest_finished_day(days_market, now_utc, bool(crypto))  # first run: latest day only
        if first is None:
            log.info(f"{name}: no finished trading day in the data yet.")
            return
        days = [first]
        acct, bench, started, keep_until = Account(cash=float(pc["start_cash"])), None, str(days[0].date()), None
        log.info(f"{name}: new account with ${acct.cash:,.2f}. First run: deciding orders on {started} only.")
    else:
        acct = Account.from_dict(state["account"])
        guard.load_state(state["risk_guard"])
        bench = Account.from_dict(state["benchmark"])
        started, keep_until = state["started"], acct.last_date
        for note in rebase_for_splits([acct, bench], state["basis_close"], market, acct.last_date):
            log.warning(f"{name}: {note}")
        days = finished_days(days_market, acct.last_date, now_utc, bool(crypto))

    def relevant() -> list[str]:
        own = [s for s, q in acct.positions.items() if q] + [o[0] for o in acct.pending]
        return list(dict.fromkeys(list(days_market.closes.columns) + [s for s in own if s in market.closes.columns]))

    problem = None
    good = []
    for d in days:
        try:
            check_prices(only(market, relevant()), d, set(crypto))
        except DataProblem as e:
            problem = e
            break
        good.append(d)
    days = good
    if not days:
        if problem is None:
            log.info(f"{name}: nothing new (last day processed: {acct.last_date}).")
        else:
            raise problem
        return

    scores = llama_scores(days, universe) if (name == "llama" and llama_scores is not None) else None
    signal_closes = market.closes[universe]        # adjusted prices, the same as the backtest uses
    value_px = market.raw_closes.ffill()           # real traded prices
    withholding = pc.get("dividend_withholding_pct", 30)
    trades, equity_rows = [], []
    for d in days:
        n_events = len(guard.events)
        divs = credit_dividends(acct, market, d, withholding)
        if bench is not None:
            credit_dividends(bench, market, d, withholding)
        i = market.closes.index.get_loc(d)
        llm_row = scores.loc[d] if scores is not None else None
        equity, filled = step_day(acct, guard, strategy, costs, set(crypto), d, market.raw_opens.loc[d],
                                  signal_closes.iloc[: i + 1], value_px.loc[d], every,
                                  sc["min_trade_pct"], llm_row)
        if bench is None:     # buy & hold starts at the first day's close, with the same money
            bench = Account(cash=0.0, positions={bench_sym: equity / value_px.at[d, bench_sym]})
        bench_value = bench.equity(value_px.loc[d])
        trades += divs + filled
        equity_rows.append({"date": d, "equity": equity, "cash": acct.cash,
                            "invested_pct": (equity - acct.cash) / equity * 100 if equity else 0.0,
                            "buy_and_hold": bench_value, "killed": guard.killed})
        log.info(f"{d.date()} {name}: ${equity:,.2f}  (buy & hold {bench_sym}: ${bench_value:,.2f})")
        for t in divs + filled:
            log.info(_fmt_trade(t))
        for _, msg in guard.events[n_events:]:
            log.warning(f"    RISK GUARD: {msg}")
    if acct.pending:
        log.info(f"    {len(acct.pending)} order(s) waiting for the next open.")

    basis = {s: float(value_px.at[days[-1], s]) for s in relevant() if np.isfinite(value_px.at[days[-1], s])}
    append_csv(folder / "trades.csv", trades, TRADE_COLUMNS, keep_until)
    append_csv(folder / "equity.csv", equity_rows, EQUITY_COLUMNS, keep_until)
    save_state(folder, {"version": 1, "name": name, "started": started, "account": acct.to_dict(),
                        "risk_guard": guard.state(), "basis_close": basis,
                        "benchmark_symbol": bench_sym, "benchmark": bench.to_dict()})
    if problem is not None:
        raise problem


# ----------------------------------------------------------------------------- whole run

def daily_market(cfg: dict, market: Market, now_utc: datetime):
    """The daily account's market: plus the stock pool, unless daily.wide_universe is off.
    Returns (market, pool) for process_account, or (None, None) if the pool's prices can't be loaded."""
    if not cfg.get("daily", {}).get("wide_universe", True):
        return market, None
    day = latest_finished_day(market, now_utc, bool(cfg["crypto"]))
    if day is None:
        return market, None
    try:
        from universe import with_pool
        wide, symbols, eligible = with_pool(market, day, log=log.info)
    except Exception as e:
        log.error(f"daily: the stock pool couldn't be loaded ({e}). The daily account catches up next run.")
        return None, None
    return wide, (symbols, eligible)


def run(cfg: dict, now_utc: datetime, paper_dir: Path = PAPER_DIR, market: Market | None = None,
        llama_scores=None, daily_data=None) -> int:
    """One paper trading run. Returns 0 if all went well, 1 if prices couldn't be downloaded,
    2 if the data looked wrong (the accounts were brought up to the day before the problem)."""
    stocks, crypto, bench = cfg["stocks"], cfg["crypto"], cfg["benchmark"]
    if market is None:
        to_load = stocks + crypto + ([bench] if bench not in stocks + crypto else [])
        log.info("Downloading fresh prices ...")
        try:
            market = load_market([s for s in to_load if s not in crypto], crypto, cfg["start_date"], refresh=True)
        except Exception as e:
            log.error(f"Price download failed ({e}). Nothing was changed; the next run catches up.")
            return 1
    if llama_scores is None and "llama" in account_names(cfg):
        try:
            llama_scores = prepare_llama(cfg, _news_days(paper_dir / "llama", now_utc))
        except Exception as e:                   # e.g. a broken news archive file: never stop the run
            log.warning(f"Llama: news/scoring step failed ({e}). The llama account continues WITHOUT Llama scores.")
            llama_scores = no_llama_scores

    if daily_data is None and "daily" in account_names(cfg):
        daily_data = daily_market(cfg, market, now_utc)

    code = 0
    for name in account_names(cfg):
        try:
            if name == "daily":
                if daily_data[0] is not None:
                    process_account(name, cfg, daily_data[0], now_utc, paper_dir / name, pool=daily_data[1])
                continue
            process_account(name, cfg, market, now_utc, paper_dir / name, llama_scores)
        except DataProblem as e:
            log.error(f"{name}: {e} Nothing was traded on that day. Check the data, then run again.")
            code = 2
    log.info("\n" + summary(cfg, paper_dir))
    return code


def _usd(x: float) -> str:
    return f"${x:,.2f}"


def _pct(x: float) -> str:
    return f"{round(x, 8) + 0.0:+.2%}"     # + 0.0 turns -0.0 (a rounding leftover) into 0.0


def summary(cfg: dict, paper_dir: Path = PAPER_DIR) -> str:
    """Both accounts and buy & hold at a glance, from the saved files (no downloads)."""
    bench_sym = cfg["benchmark"]
    table, details, bench_line, header = [], [], None, None
    for name in account_names(cfg):
        folder = paper_dir / name
        state = load_state(folder)
        if state is None or not (folder / "equity.csv").exists():
            table.append(f"{name:16s} not started yet (run paper_trade.bat)")
            continue
        eq = pd.read_csv(folder / "equity.csv")
        acct = Account.from_dict(state["account"])
        prices = pd.Series(state["basis_close"], dtype=float)
        start_cash = float(cfg["paper"]["start_cash"])
        last = eq.iloc[-1]
        day_chg = last["equity"] / eq["equity"].iloc[-2] - 1 if len(eq) > 1 else 0.0
        killed = bool(state["risk_guard"].get("killed"))
        status = f"KILLED - to restart: python paper_trade.py --rearm {name}" if killed else "ok"
        table.append(f"{name:16s} {_usd(last['equity']):>11s} {_pct(last['equity'] / start_cash - 1):>11s} "
                     f"{_pct(day_chg):>9s} {last['invested_pct']:>9.0f}%   {status}")
        if bench_line is None:
            b_chg = last["buy_and_hold"] / eq["buy_and_hold"].iloc[-2] - 1 if len(eq) > 1 else 0.0
            bench_line = (f"{'Buy & hold ' + bench_sym:16s} {_usd(last['buy_and_hold']):>11s} "
                          f"{_pct(last['buy_and_hold'] / start_cash - 1):>11s} {_pct(b_chg):>9s}")
            header = f"Paper trading - last finished US session: {last['date']}  (started {state['started']})"

        held = [(s, q, q * prices.get(s, np.nan)) for s, q in acct.positions.items() if q > 0]
        held.sort(key=lambda x: -x[2])
        details.append(f"\n{name}:")
        details.append("  Holdings: " + (", ".join(f"{s} ${v:,.2f} ({v / last['equity']:.0%})" for s, q, v in held)
                                         if held else "none, all cash"))
        if acct.pending:
            details.append("  Orders for the next open: " + ", ".join(
                f"{'BUY' if q > 0 else 'SELL'} {s} ${abs(q * r):,.2f}" for s, q, r in acct.pending))
        events = state["risk_guard"].get("events", [])[-3:]
        for d, msg in events:
            details.append(f"  Risk guard {d}: {msg}")

    lines = [header or "Paper trading", "",
             f"{'Account':16s} {'Value':>11s} {'Since start':>11s} {'Last day':>9s} {'Invested':>10s}   Status"]
    lines += table
    if bench_line:
        lines.append(bench_line)
    lines += details
    lines.append(f"\nFiles: {paper_dir}\\<account>\\trades.csv, equity.csv; log: {paper_dir}\\paper_trade.log")
    return "\n".join(lines)


def rearm(cfg: dict, name: str, paper_dir: Path = PAPER_DIR) -> int:
    """Turn a fired kill switch off again. The drawdown limit then counts from the current value."""
    folder = paper_dir / name
    state = load_state(folder)
    if state is None:
        log.error(f"No paper account called {name!r} in {paper_dir}.")
        return 1
    guard = RiskGuard(RiskLimits(**cfg["risk"]), cfg["crypto"])
    guard.load_state(state["risk_guard"])
    if not guard.killed:
        log.info(f"{name}: the kill switch is not on; nothing to do.")
        return 0
    acct = Account.from_dict(state["account"])
    equity = acct.equity(pd.Series(state["basis_close"], dtype=float))
    guard.killed = False
    guard.peak_equity = equity
    guard._log(pd.Timestamp(acct.last_date), f"Kill switch re-armed by hand at ${equity:,.2f}; the "
               f"{guard.limits.max_drawdown_kill_pct:.0%} drawdown limit now counts from here.")
    state["risk_guard"] = guard.state()
    save_state(folder, state)
    log.info(f"{name}: kill switch re-armed. Trading resumes at the next rebalance.")
    return 0


def setup_logging(paper_dir: Path) -> None:
    paper_dir.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = RotatingFileHandler(paper_dir / "paper_trade.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(fh)
    yf_log = logging.getLogger("yfinance")         # Yahoo's own warnings (e.g. "no price data found")
    yf_log.setLevel(logging.WARNING)
    yf_log.handlers.clear()
    yf_log.addHandler(fh)
    if sys.stdout is not None:                     # pythonw.exe (Task Scheduler) has no console
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(ch)
        yf_log.addHandler(ch)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper trading: fake accounts, real prices.")
    ap.add_argument("--status", action="store_true", help="show the accounts at a glance (no downloads)")
    ap.add_argument("--rearm", metavar="ACCOUNT", help="restart an account after its kill switch fired")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if args.status:
        print(summary(cfg))
        return 0
    setup_logging(PAPER_DIR)
    if args.rearm:
        return rearm(cfg, args.rearm)
    try:
        with RunLock(PAPER_DIR / ".lock"):
            log.info("===== Paper trading run =====")
            return run(cfg, datetime.now(timezone.utc))
    except AlreadyRunning as e:
        log.error(str(e))
        return 3
    except Exception:
        log.exception("Unexpected error. Accounts that hadn't been saved yet were left unchanged.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
