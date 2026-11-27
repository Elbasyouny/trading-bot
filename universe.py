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
BUY_MIN_DOLLAR_VOLUME = 10e6    # the daily bot only buys stocks trading $10 million+ a day (60-day median)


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


def download_history(symbols: list[str], start: str = "2014-01-01", log=print, end: str | None = None) -> list[str]:
    """Download (and retry) daily history; returns the symbols that are still missing.
    end (not included): leave out a session that hasn't finished yet."""
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    missing = list(symbols)
    for attempt, threads in enumerate((4, 2, 1, 1), start=1):   # gentler on each retry
        if attempt > 1:
            time.sleep(30)
        todo, missing = missing, []
        for i in range(0, len(todo), BATCH):
            part = todo[i:i + BATCH]
            got = _download(part, threads=threads, start=start, **({"end": end} if end else {}))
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


def merge_new_days(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame | None:
    """The saved history with the newly downloaded days added, or None when the whole history has
    to be downloaded again: after a split or a dividend Yahoo changes its adjusted prices for ALL
    the old days too, so old and new would no longer fit together."""
    if old is None or old.empty or new.empty:
        return None
    after = new[new.index > old.index[-1]]
    if (after["Stock Splits"].fillna(0) != 0).any() or (after["Dividends"].fillna(0) != 0).any():
        return None
    both = old.index.intersection(new.index)
    if len(both) == 0:
        return None
    cols = ["Close", "Adj Close"]
    gap = ((old.loc[both, cols] - new.loc[both, cols]).abs() / new.loc[both, cols]).max().max()
    if not gap <= 0.005:                        # also catches NaN: unsure, so download it all again
        return None
    return pd.concat([old[old.index < new.index[0]], new])


def update_history(symbols: list[str], day, log=print) -> list[str]:
    """Bring each stock's saved prices up to `day` (the latest FINISHED US session). Only stocks
    whose file doesn't end on that day are downloaded: the last month, added to the file. A stock
    with a new split or dividend gets its whole history again. Nothing after `day` is saved (a
    session still running would give a half-finished day).
    Returns the stocks still without `day` (halted, delisted, or Yahoo failing): they can't be bought."""
    day = pd.Timestamp(day).normalize()
    old = load_history(symbols)
    stale = [s for s in symbols if s not in old or old[s].index[-1] != day]
    if not stale:
        return []
    log(f"Updating prices of {len(stale)} stocks up to {day.date()} (a few minutes) ...")
    start, end = str((day - pd.Timedelta(days=30)).date()), str((day + pd.Timedelta(days=1)).date())
    todo, again = list(stale), []
    for attempt, threads in enumerate((4, 2, 1), start=1):     # gentler on each retry
        if attempt > 1:
            time.sleep(20)
        failed = []
        for i in range(0, len(todo), BATCH):
            part = todo[i:i + BATCH]
            got = _download(part, threads=threads, start=start, end=end)
            for sym in part:
                if sym not in got:
                    failed.append(sym)
                    continue
                merged = merge_new_days(old.get(sym), got[sym])
                if merged is None:
                    again.append(sym)
                else:
                    merged.to_csv(UNIVERSE_DIR / f"{sym}.csv")
        todo = failed
        if not todo:
            break
    if again:
        log(f"  {len(again)} stock(s) had a split or dividend: downloading their whole history again")
        download_history(again, log=log, end=end)
    fresh = load_history(stale)
    missing = [s for s in stale if s not in fresh or fresh[s].index[-1] != day]
    log(f"  prices up to date" + (f"; {len(missing)} without {day.date()} (they won't be bought): "
                                  f"{', '.join(missing[:20])}" if missing else ""))
    return missing


def with_pool(market, day, log=print):
    """`market` (a data.Market) plus the pool's stocks (pool.json), their prices first brought up to
    `day`, on the market's calendar. Returns (the wider market, the pool symbols added, the may-buy
    table for every symbol: the market's own ones may be bought whenever they have a price)."""
    from dataclasses import fields

    from data import Market, _split_columns
    if not POOL_JSON.exists():
        raise FileNotFoundError("No stock pool for the daily strategy yet. Make it once with:  python universe.py "
                                "--rank   then   python universe.py --download 400 --cheap 100")
    pool = [s for s in json.loads(POOL_JSON.read_text(encoding="utf-8")) if s not in market.closes.columns]
    update_history(pool, day, log=log)
    frames = load_history(pool)
    cal = market.closes.index
    parts = {s: _split_columns(f) for s, f in frames.items()}
    tables = {}
    for f in fields(Market):
        extra = pd.DataFrame({s: p[f.name] for s, p in parts.items()}).reindex(cal)
        tables[f.name] = pd.concat([getattr(market, f.name), extra], axis=1)
    eligible = pd.concat([market.closes.notna(), may_buy(frames, cal)], axis=1)
    return Market(**tables), list(frames), eligible


QUOTE_URL = "https://query1.finance.yahoo.com/v7/finance/quote"


def parse_quotes(resp: dict, by_yahoo: dict, now_utc) -> dict[str, float]:
    """Prices from Yahoo's quote answer, only from TODAY's regular session (9:30 New York on):
    before the open Yahoo still shows yesterday's close, which is not a price "now"."""
    from datetime import datetime, time as dtime, timedelta, timezone
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    opened = datetime.combine(now_utc.astimezone(ny).date(), dtime(9, 30), tzinfo=ny)
    out = {}
    for q in ((resp or {}).get("quoteResponse") or {}).get("result") or []:
        sym, px, t = by_yahoo.get(q.get("symbol")), q.get("regularMarketPrice"), q.get("regularMarketTime")
        if not (sym and px and t) or float(px) <= 0:
            continue
        when = datetime.fromtimestamp(int(t), timezone.utc)
        if opened <= when <= now_utc + timedelta(minutes=5):
            out[sym] = float(px)
    return out


def live_prices(symbols: list[str], now_utc, log=print) -> dict[str, float]:
    """The latest price of each stock in today's regular US session, from Yahoo's quote service:
    200 stocks per request, about 2 seconds for 500. Stocks without a price from today are left out."""
    from yfinance.data import YfData
    by_yahoo = {yahoo_symbol(s): s for s in symbols}
    ys, out, data = list(by_yahoo), {}, YfData()
    for i in range(0, len(ys), 200):
        part = ys[i:i + 200]
        for wait in (10, 30, None):
            try:
                resp = data.get_raw_json(QUOTE_URL, params={
                    "symbols": ",".join(part), "fields": "regularMarketPrice,regularMarketTime"})
                out.update(parse_quotes(resp, by_yahoo, now_utc))
                break
            except Exception as e:
                if wait is None:
                    log(f"  Yahoo live prices failed for {len(part)} stocks ({e})")
                    break
                time.sleep(wait)
    return out


def may_buy(frames: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Which stocks the daily bot may BUY on each day (dates x symbols, True/False): price at least
    $1 and a 60-day median of $10 million+ traded a day. Penny stocks and thinly traded ones have
    big spreads and are easy to push around. Selling is always allowed."""
    raw = pd.DataFrame({s: f["Close"] for s, f in frames.items()}).reindex(calendar)
    dollar_vol = pd.DataFrame({s: f["Close"] * f["Volume"] for s, f in frames.items()}).reindex(calendar)
    return (raw >= MIN_PRICE) & (dollar_vol.rolling(60, min_periods=40).median() >= BUY_MIN_DOLLAR_VOLUME)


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
