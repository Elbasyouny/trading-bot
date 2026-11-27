"""The wider stock universe: which of the ~6,300 stocks Binance Stocks offers the daily bot may trade.

  python universe.py --rank            # rank the stocks by how much they trade (a few minutes)
  python universe.py --download 300    # 2014-today daily prices for the top 300 of that ranking

Steps:
  1. Binance's list of stocks (one read-only call): only ones you can BUY and SELL in fractions
     (with $50 you can't buy whole $400 shares).
  2. Yahoo Finance's stock screener: every US company share (no funds) over $1 that trades at least
     300,000 shares a day, about 3,300 of them, 250 per request. Funds are left out on purpose:
     that also leaves out leveraged and inverse ETFs (funds that move 2x or 3x the market, or
     against it), which are leverage, and the bot never uses leverage.
  3. Keep the ones Binance offers, ranked by dollar volume (price x shares traded a day). A stock
     that trades a lot has small spreads (the gap between buy and sell prices) and can't be pushed
     around by a few orders.

Files: data/universe/binance_stocks.json, ranking.csv, pool.json and one price CSV per stock.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
UNIVERSE_DIR = ROOT / "data" / "universe"
RANKING_CSV = UNIVERSE_DIR / "ranking.csv"
POOL_JSON = UNIVERSE_DIR / "pool.json"
BATCH = 100
PAGE = 250
MIN_PRICE = 1.0
MIN_SHARES_A_DAY = 300_000


def yahoo_symbol(sym: str) -> str:
    """Binance writes class shares with a dot (BRK.B), Yahoo with a dash (BRK-B)."""
    return sym.replace(".", "-")


def binance_stocks(client, save: bool = True) -> list[str]:
    """Plain stock symbols you can buy and sell in fractions on Binance Stocks."""
    info = client.request("GET", "/sapi/v1/equity/market/exchangeInfo", {}, api_key=True)
    if save:
        UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
        (UNIVERSE_DIR / "binance_stocks.json").write_text(json.dumps(info), encoding="utf-8")
    return sorted(s["symbol"] for s in info.get("symbols", [])
                  if s.get("tradability") == "BUY_SELL" and s.get("fractionable")
                  and re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", s["symbol"]))


def screen_us_stocks(log=print) -> pd.DataFrame:
    """Every US company share over $1 trading 300k+ shares a day, from Yahoo's screener."""
    import yfinance as yf
    from yfinance import EquityQuery

    query = EquityQuery("and", [EquityQuery("eq", ["region", "us"]),
                                EquityQuery("gt", ["intradayprice", MIN_PRICE]),
                                EquityQuery("gt", ["avgdailyvol3m", MIN_SHARES_A_DAY])])
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        for wait in (15, 60, None):
            try:
                page = yf.screen(query, sortField="avgdailyvol3m", sortAsc=False, size=PAGE, offset=offset)
                break
            except Exception:
                if wait is None:
                    raise
                time.sleep(wait)
        total = int(page.get("total", 0))
        quotes = page.get("quotes", [])
        if not quotes:
            break
        for q in quotes:
            if q.get("quoteType") != "EQUITY":
                continue
            price, vol = q.get("regularMarketPrice"), q.get("averageDailyVolume3Month")
            if price and vol:
                rows.append({"yahoo": q["symbol"], "name": q.get("longName") or q.get("shortName", ""),
                             "price": float(price), "shares_a_day": float(vol),
                             "dollar_volume": float(price) * float(vol), "market_cap": q.get("marketCap")})
        offset += len(quotes)
        log(f"  screener: {offset}/{total}")
    return pd.DataFrame(rows).drop_duplicates("yahoo")


def rank(binance: list[str], log=print) -> pd.DataFrame:
    """Binance stocks found by the screener, most traded (in dollars) first."""
    screened = screen_us_stocks(log)
    by_yahoo = {yahoo_symbol(s): s for s in binance}
    screened["symbol"] = screened["yahoo"].map(by_yahoo)
    r = screened.dropna(subset=["symbol"]).sort_values("dollar_volume", ascending=False)
    return r[["symbol", "name", "price", "shares_a_day", "dollar_volume", "market_cap"]].reset_index(drop=True)


def _download(symbols: list[str], threads: int = 4, **kw) -> dict[str, pd.DataFrame]:
    """Daily prices for many stocks at once. Only a few at a time in parallel: more makes this PC's
    name lookups for Yahoo time out."""
    import yfinance as yf

    out = {}
    ysyms = [yahoo_symbol(s) for s in symbols]
    for wait in (15, 60, None):
        try:
            df = yf.download(ysyms, auto_adjust=False, actions=True, group_by="ticker", threads=threads,
                             progress=False, **kw)
            break
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)
    for sym, ysym in zip(symbols, ysyms):
        if ysym not in df.columns.get_level_values(0):
            continue
        d = df[ysym].dropna(subset=["Close"]).copy()
        if d.empty:
            continue
        idx = pd.DatetimeIndex(d.index)
        d.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        for col in ("Dividends", "Stock Splits"):
            if col not in d:
                d[col] = 0.0
        out[sym] = d[["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]]
    return out


def download_history(symbols: list[str], start: str = "2014-01-01", log=print) -> list[str]:
    """Download (and retry once) daily history; returns the symbols that are still missing."""
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    missing = list(symbols)
    for attempt, threads in enumerate((4, 2, 1, 1), start=1):   # gentler on each retry
        if attempt > 1:
            time.sleep(30)
        todo, missing = missing, []
        for i in range(0, len(todo), BATCH):
            part = todo[i:i + BATCH]
            got = _download(part, threads=threads, start=start)
            for sym, d in got.items():
                d.to_csv(UNIVERSE_DIR / f"{sym}.csv")
            missing += [s for s in part if s not in got]
            log(f"  downloaded {min(i + BATCH, len(todo))}/{len(todo)} (try {attempt}, {len(missing)} missing)")
        if not missing:
            break
    return missing


def load_history(symbols: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for sym in symbols:
        p = UNIVERSE_DIR / f"{sym}.csv"
        if p.exists():
            out[sym] = pd.read_csv(p, index_col=0, parse_dates=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Rank Binance stocks and download their prices.")
    ap.add_argument("--rank", action="store_true", help="rank the Binance stocks by dollar volume")
    ap.add_argument("--download", type=int, metavar="N", help="download history for the top N of the ranking")
    ap.add_argument("--cheap", type=int, default=0, metavar="M",
                    help="also the M most traded stocks under $10 (the top N has very few)")
    args = ap.parse_args()
    say = lambda m: print(m, flush=True)   # noqa: E731
    if args.rank:
        from binance_api import MAINNET, BinanceClient, load_env
        env = load_env(ROOT / ".env")
        client = BinanceClient(env.get("BINANCE_API_KEY"), env.get("BINANCE_API_SECRET"), MAINNET)
        syms = binance_stocks(client)
        say(f"Binance Stocks: {len(syms)} stocks you can buy and sell in fractions.")
        r = rank(syms, log=say)
        r.to_csv(RANKING_CSV, index=False)
        say(f"{len(r)} of them pass the screener. Saved {RANKING_CSV}")
    if args.download:
        r = pd.read_csv(RANKING_CSV)
        top = list(r["symbol"].head(args.download))
        top += [s for s in r.loc[r["price"] < 10, "symbol"].head(args.cheap) if s not in top]
        today = pd.Timestamp.now().normalize()
        done = {s for s in top if (UNIVERSE_DIR / f"{s}.csv").exists()
                and pd.Timestamp.fromtimestamp((UNIVERSE_DIR / f"{s}.csv").stat().st_mtime).normalize() >= today}
        missing = download_history([s for s in top if s not in done], log=say)   # a rerun only fetches the rest
        pool = [s for s in top if s not in missing]
        POOL_JSON.write_text(json.dumps(pool), encoding="utf-8")
        say(f"Pool: {len(pool)} stocks with history" + (f"; no data for {missing}" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
