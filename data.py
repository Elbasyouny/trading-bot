"""Download and cache daily price data.

- US stocks come from Yahoo Finance (through the yfinance library).
- Crypto comes from Binance's public market-data API (no API key needed).

Each symbol is saved as a CSV (comma-separated values) file in the data/
folder, so it is downloaded only once. Run with --refresh to re-download.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
ONE_DAY_MS = 24 * 60 * 60 * 1000


def _cache_path(symbol: str) -> Path:
    return DATA_DIR / f"{symbol}.csv"


def _read_cache(symbol: str) -> pd.DataFrame | None:
    path = _cache_path(symbol)
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    return None


def download_stock(symbol: str, start: str) -> pd.DataFrame:
    """Daily prices for one US stock or ETF (exchange-traded fund), adjusted for splits and dividends."""
    import yfinance as yf  # imported here so --demo mode works without it installed

    hist = yf.Ticker(symbol).history(start=start, auto_adjust=True)
    if hist.empty:
        raise RuntimeError(f"No data returned for {symbol}. Check the ticker symbol.")
    idx = pd.DatetimeIndex(hist.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    hist.index = idx.normalize()
    return hist[["Open", "High", "Low", "Close", "Volume"]]


def download_crypto(symbol: str, start: str) -> pd.DataFrame:
    """Daily candles for one Binance spot pair, e.g. BTCUSDT. Times are UTC (Coordinated Universal Time)."""
    import requests

    start_ms = int(pd.Timestamp(start).timestamp() * 1000)
    rows: list[list] = []
    while True:
        resp = requests.get(
            BINANCE_KLINES_URL,
            params={"symbol": symbol, "interval": "1d", "startTime": start_ms, "limit": 1000},
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < 1000:
            break
        start_ms = batch[-1][0] + ONE_DAY_MS
        time.sleep(0.2)  # stay well under Binance's rate limit

    if not rows:
        raise RuntimeError(f"No data returned for {symbol}. Check the pair name (e.g. BTCUSDT).")

    cols = ["open_time", "Open", "High", "Low", "Close", "Volume", "close_time",
            "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
    df = pd.DataFrame(rows, columns=cols)
    # Drop today's candle if it hasn't closed yet (it would leak a half-finished day).
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] < now_ms]
    df.index = pd.DatetimeIndex(pd.to_datetime(df["open_time"], unit="ms")).normalize()
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def load_prices(stocks: list[str], crypto: list[str], start: str, refresh: bool = False):
    """Return (opens, closes): two DataFrames, one column per symbol, one row per stock-market day.

    Crypto trades 7 days a week, but the bot rebalances on stock-market days,
    so crypto is sampled on the same calendar. Days before a coin existed are NaN (empty).
    """
    DATA_DIR.mkdir(exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    for sym in stocks + crypto:
        df = None if refresh else _read_cache(sym)
        if df is None:
            print(f"Downloading {sym} ...")
            df = download_stock(sym, start) if sym in stocks else download_crypto(sym, start)
            df.to_csv(_cache_path(sym))
        frames[sym] = df[df.index >= pd.Timestamp(start)]

    if stocks:
        calendar = sorted(set().union(*(frames[s].index for s in stocks)))
    else:
        calendar = sorted(set().union(*(frames[s].index for s in crypto)))
    calendar = pd.DatetimeIndex(calendar)

    opens = pd.DataFrame({s: frames[s]["Open"] for s in frames}).reindex(calendar)
    closes = pd.DataFrame({s: frames[s]["Close"] for s in frames}).reindex(calendar)
    return opens, closes


def make_demo_prices(stocks: list[str], crypto: list[str], start: str = "2015-01-01",
                     end: str = "2025-12-31", seed: int = 7):
    """Fake prices for testing that the code runs. Results on these mean NOTHING about real markets."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)

    # Alternate bull and bear stretches so the strategy has trends to react to.
    regime = np.empty(n)
    i = 0
    while i < n:
        length = int(rng.integers(120, 400))
        regime[i:i + length] = rng.choice([1.0, -1.0], p=[0.65, 0.35])
        i += length

    opens, closes = {}, {}
    for sym in stocks + crypto:
        is_crypto = sym in crypto
        annual_vol = rng.uniform(0.6, 0.9) if is_crypto else rng.uniform(0.15, 0.35)
        drift = np.where(regime > 0, 0.25, -0.30) * (2.0 if is_crypto else 1.0) + rng.normal(0, 0.05)
        daily = drift / 252 + annual_vol / np.sqrt(252) * rng.standard_normal(n)
        close = 100 * np.exp(np.cumsum(daily))
        gap = annual_vol / np.sqrt(252) * 0.3 * rng.standard_normal(n)
        open_ = np.empty(n)
        open_[0] = 100.0
        open_[1:] = close[:-1] * np.exp(gap[1:])
        if is_crypto:  # pretend crypto only starts trading in 2017, like real Binance pairs
            missing = dates < pd.Timestamp("2017-09-01")
            close[missing] = np.nan
            open_[missing] = np.nan
        opens[sym], closes[sym] = open_, close
    return pd.DataFrame(opens, index=dates), pd.DataFrame(closes, index=dates)
