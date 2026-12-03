"""Research: would checking EVERY HOUR do better than the daily bot? (Nothing here trades.)

  python research_hourly.py --download     # ~2 years of hourly prices (Yahoo keeps 730 days)
  python research_hourly.py                # run the tests below and print the table

Three bots, the same stocks (your 7 config stocks + the ~500-stock pool; crypto left out of this
test), the same costs, the same risk limits, $1,000 each:
  daily        the current bot: decides once a day from the closing prices, trades at the next open.
  daily-hourly the same rule, but checked every hour with the price at that moment: it can buy a
               dip the same day it happens, and sell the hour a stock bounces (e.g. +10% by lunch).
  hourly       the same rule on hourly bars: buy when the 2-hour RSI is under 10 above the
               200-hour average, sell when the price is back above the 5-hour average.
All settings are the textbook ones, fixed BEFORE running this. All of this data is from after
2022 (the out-of-sample period), so per the project rules nothing may be tuned on it.

How hours work: a decision uses the price at the END of an hour bar and fills at the OPEN of the
next bar (the next morning for the last bar), with the same slippage as the daily tests. Yahoo's
hour bars are 9:30-10:30 ... 15:30-16:00 New York (7 a day). Every hard limit applies; the
10-orders-a-day limit is counted over the whole day, not per decision. The kill switch is checked
every hour; the 3% daily-loss freeze at each close, as in live trading.

Wide-universe results are too optimistic (survivorship bias: today's list, failed stocks missing).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HOURLY_DIR = ROOT / "data" / "hourly"
OUT = ROOT / "results" / "hourly"
NEW_YORK = "America/New_York"
BATCH = 100


def symbols_to_test(cfg: dict) -> list[str]:
    from universe import POOL_JSON
    pool = json.loads(POOL_JSON.read_text(encoding="utf-8"))
    return list(dict.fromkeys(list(cfg["stocks"]) + pool))


def _download_hourly(symbols: list[str], start: str, end: str, threads: int) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    from universe import yahoo_symbol
    ysyms = [yahoo_symbol(s) for s in symbols]
    df = yf.download(ysyms, start=start, end=end, interval="1h", auto_adjust=False, prepost=False,
                     group_by="ticker", threads=threads, progress=False)
    out = {}
    for sym, ysym in zip(symbols, ysyms):
        if df is None or df.empty or ysym not in df.columns.get_level_values(0):
            continue
        d = df[ysym].dropna(subset=["Open", "Close"])
        if d.empty:
            continue
        idx = pd.DatetimeIndex(d.index)
        idx = idx.tz_convert(NEW_YORK).tz_localize(None) if idx.tz is not None else idx
        out[sym] = pd.DataFrame({"Open": d["Open"].values, "Close": d["Close"].values,
                                 "Volume": d["Volume"].values}, index=idx)
    return out


def download(symbols: list[str], log=print) -> list[str]:
    """Hourly bars for the last ~2 years into data/hourly/. Gentle: this PC's name lookups for
    Yahoo time out when too many downloads run at once. Returns the symbols still missing."""
    HOURLY_DIR.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now().normalize()
    start, end = str((today - pd.Timedelta(days=725)).date()), str(today.date())   # today's bars aren't final
    missing = list(symbols)
    for attempt, threads in enumerate((4, 2, 1, 1), start=1):
        if attempt > 1:
            time.sleep(30)
        todo, missing = missing, []
        for i in range(0, len(todo), BATCH):
            part = todo[i:i + BATCH]
            try:
                got = _download_hourly(part, start, end, threads)
            except Exception as e:
                log(f"  batch failed ({e}); will retry")
                got = {}
            for sym, d in got.items():
                d.to_csv(HOURLY_DIR / f"{sym}.csv")
            missing += [s for s in part if s not in got]
            log(f"  hourly {min(i + BATCH, len(todo))}/{len(todo)} (try {attempt}, {len(missing)} missing)")
        if not missing:
            break
    return missing


# ----------------------------------------------------------------------------- the hourly simulator

MODES = ("daily", "daily-hourly", "hourly")


def simulate(mode: str, h_open: pd.DataFrame, h_close: pd.DataFrame, daily_close: pd.DataFrame,
             eligible: pd.DataFrame, costs, limits, start_cash: float, first_bar: int) -> dict:
    """Run one bot over the hour bars from h_close.index[first_bar] on.
    h_open/h_close: hour bars (rows = bar start times, New York), daily_close: official daily
    closes (split-adjusted, rows = dates), eligible: dates x symbols, True = may be bought after
    that day's close. Returns the equity at each day's close, the trades and the risk events."""
    from engine import Account, _fill_pending, decide_orders
    from risk import RiskGuard
    from strategy import DipBuyStrategy

    if mode not in MODES:
        raise ValueError(mode)
    # What may be bought DURING day D is what was known at the close of D-1.
    known = eligible if mode == "daily" else eligible.shift(1, fill_value=False)
    strategy = DipBuyStrategy(eligible=known)
    guard = RiskGuard(limits, [])
    acct = Account(cash=float(start_cash))
    value_px = h_close.ffill()
    bars = h_close.index[first_bar:]
    days = bars.normalize()
    hourly_checks = mode != "daily"
    equity_by_day, trades, capped_days = {}, [], set()
    orders_today, today = 0, None

    for k, ts in enumerate(bars):
        d = days[k]
        if d != today:
            today, orders_today = d, 0
        if acct.pending:                                   # orders decided at the previous bar's close
            room = limits.max_orders_per_day - orders_today
            pending = sorted(acct.pending, key=lambda o: o[1])        # sells first
            if len(pending) > room:
                capped_days.add(d)
            acct.pending = pending[:max(room, 0)]
            filled = _fill_pending(acct, guard, costs, set(), ts, h_open.loc[ts])
            orders_today += len(filled)
            trades += filled
        equity = acct.equity(value_px.loc[ts])
        last_bar_today = k == len(bars) - 1 or days[k + 1] != d
        if hourly_checks:                                  # an hourly bot checks the kill switch every hour
            guard.peak_equity = equity if guard.peak_equity is None else max(guard.peak_equity, equity)
            if not guard.killed and equity <= guard.peak_equity * (1 - limits.max_drawdown_kill_pct):
                guard.killed = True
                guard._log(ts, f"KILL SWITCH: {1 - equity / guard.peak_equity:.1%} below peak.")
        if last_bar_today:
            guard.update_equity(d, equity)                 # daily-loss freeze for the next day (+ kill switch)
            equity_by_day[d] = equity
        if k == len(bars) - 1 or (not hourly_checks and not last_bar_today):
            continue
        if guard.killed:
            acct.pending = [[s, -q, value_px.at[ts, s]] for s, q in acct.positions.items() if q > 0]
            continue
        if mode == "daily":                                # the day's official closes
            hist = daily_close.loc[:d].iloc[-260:]
        elif mode == "daily-hourly":                       # past closes + the price right now as "today"
            past = daily_close.loc[:d - pd.Timedelta(days=1)].iloc[-259:]
            hist = pd.concat([past, h_close.loc[[ts]].set_axis([d])])
        else:                                              # hour bars up to now
            hist = h_close.loc[:ts].iloc[-260:]
        orders = decide_orders(acct, guard, strategy, set(), ts, hist, value_px.loc[ts], equity, 0.03, None)
        acct.pending = [[o.symbol, o.qty, o.ref_price] for o in orders]

    return {"equity": pd.Series(equity_by_day, dtype=float), "trades": pd.DataFrame(trades),
            "events": guard.events, "capped_days": len(capped_days)}


def scorecard(name: str, res: dict, spy: pd.Series) -> dict:
    from backtest import performance
    from research_daily import round_trips
    eq = res["equity"]
    p, pb = performance(eq), performance(spy.reindex(eq.index).ffill())
    t = res["trades"]
    rt = round_trips(t) if len(t) else pd.DataFrame()
    if len(rt):
        held = (pd.to_datetime(rt["sold"]) - pd.to_datetime(rt["bought"])).dt.total_seconds() / 86400
    weeks = max(len(eq) / 5, 1)
    kill = next((str(pd.Timestamp(d).date()) for d, m in res["events"] if m.startswith("KILL")), "")
    return {"bot": name, "from": eq.index[0].date(), "to": eq.index[-1].date(),
            "total": p.get("Total return"), "per_year": p.get("CAGR (compound annual growth rate)"),
            "worst_drop": p.get("Max drawdown (worst drop from a peak)"),
            "sharpe": p.get("Sharpe ratio (return per unit of risk)"),
            "spy_per_year": pb.get("CAGR (compound annual growth rate)"),
            "spy_worst_drop": pb.get("Max drawdown (worst drop from a peak)"),
            "trades_per_week": len(t) / weeks, "finished_trades": len(rt),
            "winning_trades": float((rt["pnl"] > 0).mean()) if len(rt) else np.nan,
            "avg_trade": float(rt["pnl_pct"].mean()) if len(rt) else np.nan,
            "avg_days_held": float(held.mean()) if len(rt) else np.nan,
            "sold_same_day": float((held < 0.5).mean()) if len(rt) else np.nan,
            "days_at_order_limit": res["capped_days"], "kill_switch": kill}


def load_all(cfg: dict):
    """Hour bars, daily closes, the may-buy table and SPY (with dividends) for every stock that has
    both hourly and daily prices."""
    from universe import load_history, may_buy
    want = symbols_to_test(cfg)
    hourly = {}
    for s in want:
        p = HOURLY_DIR / f"{s}.csv"
        if p.exists():
            f = pd.read_csv(p, index_col=0, parse_dates=True)
            hourly[s] = f[~f.index.duplicated(keep="last")]
    daily = load_history(want)
    for s in want:                                         # config ETFs (SPY, QQQ) aren't in the pool folder
        if s not in daily and (ROOT / "data" / f"{s}.csv").exists():
            daily[s] = pd.read_csv(ROOT / "data" / f"{s}.csv", index_col=0, parse_dates=True)
    syms = [s for s in want if s in hourly and s in daily]
    # The hour-bar calendar: every bar time at least half the stocks have (odd stray bars left out).
    counts = pd.Series(np.concatenate([hourly[s].index.values for s in syms])).value_counts()
    cal_h = pd.DatetimeIndex(sorted(counts.index[counts >= len(syms) / 2]))
    h_open = pd.DataFrame({s: hourly[s]["Open"] for s in syms}).reindex(cal_h)
    h_close = pd.DataFrame({s: hourly[s]["Close"] for s in syms}).reindex(cal_h)
    cal_d = daily["SPY"].index
    d_close = pd.DataFrame({s: daily[s]["Close"] for s in syms}).reindex(cal_d)
    eligible = may_buy({s: daily[s] for s in syms}, cal_d)
    spy = daily["SPY"]["Adj Close"]
    return h_open, h_close, d_close, eligible, spy, syms


def table(rows: list[dict]) -> str:
    head = (f"{'bot':28s}{'per year':>9s}{'worst drop':>11s}{'trades/wk':>10s}{'win %':>7s}"
            f"{'avg trade':>10s}{'days held':>10s}{'same day':>9s}{'SPY/yr':>8s}")
    lines = [head]
    for r in rows:
        lines.append(f"{r['bot']:28s}{r['per_year']:>9.1%}{r['worst_drop']:>11.1%}{r['trades_per_week']:>10.1f}"
                     f"{r['winning_trades']:>7.0%}{r['avg_trade']:>10.2%}{r['avg_days_held']:>10.1f}"
                     f"{r['sold_same_day']:>9.0%}{r['spy_per_year']:>8.1%}"
                     + (f"  KILL SWITCH {r['kill_switch']}" if r["kill_switch"] else "")
                     + (f"  order limit hit on {r['days_at_order_limit']} days" if r["days_at_order_limit"] else ""))
    return "\n".join(lines)


def main_run() -> int:
    from dataclasses import replace
    import yaml
    from engine import Costs
    from risk import RiskLimits
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    h_open, h_close, d_close, eligible, spy, syms = load_all(cfg)
    print(f"{len(syms)} stocks, {len(h_close)} hour bars from {h_close.index[0]} to {h_close.index[-1]}", flush=True)
    costs = Costs(**cfg["costs"])
    double = replace(costs, stock_slippage_pct=2 * costs.stock_slippage_pct,   # fees stay as they are
                     crypto_slippage_pct=2 * costs.crypto_slippage_pct)
    limits = RiskLimits(**cfg["risk"])
    # Research only, never for trading: the same bots with the kill switch off, to see how the rules
    # themselves did after a crash that would have stopped them. Your real limits don't change.
    no_kill = RiskLimits(**{**cfg["risk"], "max_drawdown_kill_pct": 1.0})
    first_bar = 201                                        # the hourly rule needs 200 hour bars of history
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    for label, c, lim in (("", costs, limits), (", 2x costs", double, limits),
                          (", kill switch off", costs, no_kill)):
        for mode in MODES:
            t0 = time.time()
            res = simulate(mode, h_open, h_close, d_close, eligible, c, lim, cfg["start_cash"], first_bar)
            rows.append(scorecard(mode + label, res, spy))
            res["trades"].to_csv(OUT / f"trades_{mode}{label.replace(', ', '_').replace(' ', '_')}.csv", index=False)
            print(f"  {mode}{label}: {len(res['trades'])} trades ({time.time() - t0:.0f} s)", flush=True)
    text = table(rows)
    print("\n" + text)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    print(f"\nSaved to {OUT}")
    return 0


def main_download() -> int:
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    syms = symbols_to_test(cfg)
    missing = download(syms, log=lambda m: print(m, flush=True))
    print(f"Hourly prices for {len(syms) - len(missing)} of {len(syms)} stocks"
          + (f"; missing: {missing}" if missing else ""), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    raise SystemExit(main_download() if ap.parse_args().download else main_run())
