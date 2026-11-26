"""Collects news headlines for each symbol and keeps a growing archive.

Sources (free, no API key):
  - Google News RSS (RSS = a simple news-feed format) search per symbol
  - Yahoo Finance headlines (through yfinance), stocks only

Archive: data/news/headlines.csv. Every run adds new headlines and skips ones it
already has. Over weeks this becomes the training data for fine-tuning Llama.
"""
from __future__ import annotations

import email.utils
import hashlib
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

NEWS_DIR = Path(__file__).parent / "data" / "news"
HEADLINES_CSV = NEWS_DIR / "headlines.csv"
GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"
COLUMNS = ["id", "symbol", "published_utc", "title", "source", "fetched_utc"]


def _make_id(symbol: str, title: str) -> str:
    key = f"{symbol}|{' '.join(title.lower().split())}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def _row(symbol: str, published, title: str, source: str) -> dict:
    return {"id": _make_id(symbol, title), "symbol": symbol,
            "published_utc": pd.Timestamp(published).tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S"),
            "title": title.strip(), "source": (source or "").strip(),
            "fetched_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S")}


def parse_google_rss(xml_bytes: bytes, symbol: str) -> list[dict]:
    rows = []
    root = ET.fromstring(xml_bytes)
    for item in root.iter("item"):
        title = item.findtext("title") or ""
        source = item.findtext("source") or ""
        pub = item.findtext("pubDate")
        if not title or not pub:
            continue
        if source and title.endswith(f" - {source}"):   # Google appends " - Publisher"
            title = title[: -len(f" - {source}")]
        try:
            published = pd.Timestamp(email.utils.parsedate_to_datetime(pub))
            if published.tzinfo is None:
                published = published.tz_localize("UTC")
        except (TypeError, ValueError):
            continue
        rows.append(_row(symbol, published, title, source))
    return rows


def parse_yahoo_news(items: list, symbol: str) -> list[dict]:
    """Handles both the older and newer yfinance news formats."""
    rows = []
    for it in items or []:
        content = it.get("content") if isinstance(it, dict) else None
        if content:  # newer format
            title = content.get("title") or ""
            pub = content.get("pubDate") or content.get("displayTime")
            source = (content.get("provider") or {}).get("displayName", "Yahoo")
            published = pd.Timestamp(pub) if pub else None
        else:        # older format
            title = it.get("title") or ""
            ts = it.get("providerPublishTime")
            source = it.get("publisher", "Yahoo")
            published = pd.Timestamp(ts, unit="s", tz="UTC") if ts else None
        if not title or published is None:
            continue
        if published.tzinfo is None:
            published = published.tz_localize("UTC")
        rows.append(_row(symbol, published, title, source))
    return rows


def fetch_google(symbol: str, name: str, is_crypto: bool, days: int = 2) -> list[dict]:
    import requests
    query = f"{name} {'crypto' if is_crypto else 'stock'} when:{days}d"
    resp = requests.get(GOOGLE_NEWS_RSS, timeout=20,
                        params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
                        headers={"User-Agent": "Mozilla/5.0 (trading-bot news reader)"})
    resp.raise_for_status()
    return parse_google_rss(resp.content, symbol)


def fetch_yahoo(symbol: str) -> list[dict]:
    import yfinance as yf
    return parse_yahoo_news(yf.Ticker(symbol).news, symbol)


def load_archive() -> pd.DataFrame:
    if HEADLINES_CSV.exists():
        return pd.read_csv(HEADLINES_CSV, dtype=str)
    return pd.DataFrame(columns=COLUMNS)


def update_news(symbols: list[str], names: dict, crypto: list[str], log=print, days: int = 2) -> int:
    """Fetch fresh headlines (Google News: the last `days` days) for every symbol and append the
    new ones. Returns how many were new."""
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    archive = load_archive()
    seen = set(archive["id"])
    new_rows = []
    for sym in symbols:
        name = names.get(sym, sym)
        fetched = []
        try:
            fetched += fetch_google(sym, name, sym in crypto, days=days)
        except Exception as e:  # one failing source shouldn't stop the run
            log(f"  News: Google News failed for {sym}: {e}")
        if sym not in crypto:
            try:
                fetched += fetch_yahoo(sym)
            except Exception as e:
                log(f"  News: Yahoo failed for {sym}: {e}")
        for r in fetched:
            if r["id"] not in seen:
                seen.add(r["id"])
                new_rows.append(r)
        time.sleep(0.5)  # be polite to the news servers
    if new_rows:
        out = pd.concat([archive, pd.DataFrame(new_rows, columns=COLUMNS)], ignore_index=True)
        out.to_csv(HEADLINES_CSV, index=False)
    return len(new_rows)
