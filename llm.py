"""The Llama news analyst. Runs on your own PC through Ollama (no internet AI, no fees).

For each new headline it asks Llama: "How will this likely move <symbol> over the
next 5 trading days?" and stores a score from -1 (very negative) to +1 (very positive).
Scores are saved to data/news/scores.csv, so each headline is only scored once.

daily_llm_scores() turns them into one score per symbol per trading day, using
only headlines published BEFORE that day's US market close (no peeking ahead).

Quick test:  python llm.py --test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from news import NEWS_DIR, load_archive

# 127.0.0.1, not "localhost": on Windows, localhost tries IPv6 (::1) first, Ollama only listens on
# IPv4, and every request waited 2 seconds for the fallback (2.4 s per headline instead of 0.4 s).
OLLAMA_URL = "http://127.0.0.1:11434"
SCORES_CSV = NEWS_DIR / "scores.csv"
SCORE_COLUMNS = ["id", "symbol", "score", "reason", "model"]

PROMPT = """You are a careful equity and crypto analyst.
Rate how this news headline is likely to affect the price of {name} ({symbol}) over the next 5 trading days.

Headline: "{title}"

Rules:
- Use 0 if the headline is irrelevant to {name}, already old news, or unclear.
- Use values near -1 or +1 only for clearly major news.
Answer with JSON only, in this exact form:
{{"score": <number from -1 to 1>, "reason": "<at most 15 words>"}}"""


def ollama_status(model: str) -> tuple[bool, str]:
    """(ready?, message). Checks Ollama is running and the model is downloaded."""
    import requests
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        resp.raise_for_status()
    except Exception:
        return False, "Ollama isn't running. Open the Ollama app (or run 'ollama serve')."
    names = [m.get("name", "") for m in resp.json().get("models", [])]
    if model in names or f"{model}:latest" in names:
        return True, f"Ollama ready with {model}."
    return False, f"Model {model} isn't downloaded. Run check_llama.bat (or 'ollama pull {model}')."


def parse_reply(text: str) -> tuple[float, str]:
    """Pull the score out of Llama's reply; anything malformed counts as 0 (no opinion)."""
    try:
        data = json.loads(text)
        score = float(data.get("score", 0.0))
        reason = str(data.get("reason", ""))[:200]
    except (ValueError, TypeError, AttributeError):
        return 0.0, "unparseable reply"
    if not np.isfinite(score):
        return 0.0, "unparseable reply"
    return float(np.clip(score, -1.0, 1.0)), reason


def score_headline(symbol: str, name: str, title: str, model: str, timeout: int = 120) -> tuple[float, str]:
    import requests
    payload = {"model": model, "stream": False, "format": "json",
               "options": {"temperature": 0},
               "messages": [{"role": "user",
                             "content": PROMPT.format(name=name, symbol=symbol, title=title)}]}
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    return parse_reply(resp.json()["message"]["content"])


def load_scores() -> pd.DataFrame:
    if SCORES_CSV.exists():
        return pd.read_csv(SCORES_CSV, dtype={"id": str, "symbol": str, "reason": str, "model": str})
    return pd.DataFrame(columns=SCORE_COLUMNS)


def score_new_headlines(names: dict, model: str, max_items: int = 300, log=print) -> int:
    """Score headlines that don't have a score yet (newest first). Returns how many were scored."""
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    headlines = load_archive()
    scores = load_scores()
    done = set(scores["id"])
    todo = headlines[~headlines["id"].isin(done)].sort_values("published_utc", ascending=False)
    todo = todo.head(max_items)
    rows = []
    for k, (_, h) in enumerate(todo.iterrows(), 1):
        try:
            s, why = score_headline(h["symbol"], names.get(h["symbol"], h["symbol"]), h["title"], model)
        except Exception as e:
            log(f"  Llama: stopped after {k - 1} headlines ({e}).")
            break
        rows.append({"id": h["id"], "symbol": h["symbol"], "score": s, "reason": why, "model": model})
        if k % 25 == 0:
            log(f"  Llama: scored {k}/{len(todo)} headlines...")
    if rows:
        out = pd.concat([scores, pd.DataFrame(rows, columns=SCORE_COLUMNS)], ignore_index=True)
        out.to_csv(SCORES_CSV, index=False)
    return len(rows)


def daily_llm_scores(dates: pd.DatetimeIndex, symbols: list[str], window_days: int = 3) -> pd.DataFrame:
    """One score per (trading day, symbol): the average of headlines from the last `window_days`,
    counting only headlines published by 20:00 UTC (at or before the 4pm New York close in both
    summer and winter time). Days with no headlines get 0 (no opinion)."""
    out = pd.DataFrame(0.0, index=dates, columns=symbols)
    headlines, scores = load_archive(), load_scores()
    if headlines.empty or scores.empty:
        return out
    df = scores.merge(headlines[["id", "published_utc"]], on="id", how="inner")
    df["published_utc"] = pd.to_datetime(df["published_utc"])
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)
    for d in dates:
        cutoff = pd.Timestamp(d).normalize() + pd.Timedelta(hours=20)  # 20:00 UTC <= US close
        window = df[(df["published_utc"] <= cutoff) &
                    (df["published_utc"] > cutoff - pd.Timedelta(days=window_days))]
        if window.empty:
            continue
        means = window.groupby("symbol")["score"].mean()
        for sym, val in means.items():
            if sym in out.columns:
                out.at[d, sym] = float(val)
    return out


if __name__ == "__main__":
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="score two sample headlines")
    args = ap.parse_args()
    import time
    cfg = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text(encoding="utf-8"))
    model = cfg["llm"]["model"]
    ok, msg = ollama_status(model)
    print(msg)
    if ok and args.test:
        for sym, title in [("NVDA", "Nvidia beats earnings expectations and raises full-year guidance"),
                           ("AAPL", "Apple faces EU antitrust fine and iPhone sales slowdown in China"),
                           ("BTCUSDT", "Bitcoin falls 8% as exchange hack spooks crypto investors")]:
            t0 = time.time()
            s, why = score_headline(sym, cfg["names"].get(sym, sym), title, model)
            print(f"{sym}: {s:+.2f}  ({why})  <- {title}   [{time.time() - t0:.2f} s]")
        print("(The first headline also includes loading the model into video memory, so it is slower.)")
