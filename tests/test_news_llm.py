"""Tests for news.py (headline parsing and archive) and llm.py (reply parsing, daily scores).
No network and no Ollama needed.

Run from the project folder:   .venv\\Scripts\\python -m pytest
"""
from __future__ import annotations

import pandas as pd
import pytest

import llm
import news

RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item><title>Nvidia beats estimates - Reuters</title><source url="https://reuters.com">Reuters</source>
        <pubDate>Wed, 25 Nov 2026 21:30:00 GMT</pubDate></item>
  <item><title>No date here - Blog</title><source>Blog</source></item>
  <item><title>Chip stocks rally</title><pubDate>Wed, 25 Nov 2026 16:00:00 -0500</pubDate></item>
</channel></rss>"""


def test_google_rss_is_parsed_to_utc_and_publisher_suffix_removed():
    rows = news.parse_google_rss(RSS, "NVDA")
    assert [r["title"] for r in rows] == ["Nvidia beats estimates", "Chip stocks rally"]
    assert rows[0]["source"] == "Reuters"
    assert rows[0]["published_utc"] == "2026-11-25 21:30:00"
    assert rows[1]["published_utc"] == "2026-11-25 21:00:00"     # 16:00 New York winter time = 21:00 UTC


def test_yahoo_news_both_formats():
    new_format = [{"id": "x", "content": {"title": "Apple hits record", "pubDate": "2026-11-25T14:30:00Z",
                                          "provider": {"displayName": "Bloomberg"}}}]
    old_format = [{"title": "Apple slips", "providerPublishTime": 1764081000, "publisher": "AP"}]
    rows = news.parse_yahoo_news(new_format, "AAPL") + news.parse_yahoo_news(old_format, "AAPL")
    assert [(r["title"], r["source"]) for r in rows] == [("Apple hits record", "Bloomberg"), ("Apple slips", "AP")]
    assert rows[0]["published_utc"] == "2026-11-25 14:30:00"


def test_archive_keeps_each_headline_once(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "NEWS_DIR", tmp_path)
    monkeypatch.setattr(news, "HEADLINES_CSV", tmp_path / "headlines.csv")
    monkeypatch.setattr(news.time, "sleep", lambda s: None)
    monkeypatch.setattr(news, "fetch_google", lambda sym, name, is_crypto, days=2: news.parse_google_rss(RSS, sym))
    monkeypatch.setattr(news, "fetch_yahoo", lambda sym: [])
    assert news.update_news(["NVDA"], {"NVDA": "Nvidia"}, []) == 2
    assert news.update_news(["NVDA"], {"NVDA": "Nvidia"}, []) == 0      # same headlines again: nothing new
    assert len(news.load_archive()) == 2


def test_a_failing_news_source_does_not_stop_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "NEWS_DIR", tmp_path)
    monkeypatch.setattr(news, "HEADLINES_CSV", tmp_path / "headlines.csv")
    monkeypatch.setattr(news.time, "sleep", lambda s: None)

    def broken(*a, **k):
        raise ConnectionError("no internet")

    monkeypatch.setattr(news, "fetch_google", broken)
    monkeypatch.setattr(news, "fetch_yahoo", lambda sym: news.parse_google_rss(RSS, sym))
    messages = []
    assert news.update_news(["NVDA"], {}, [], log=messages.append) == 2
    assert "Google News failed for NVDA" in messages[0]


@pytest.mark.parametrize("reply, expected", [
    ('{"score": 0.6, "reason": "strong earnings"}', (0.6, "strong earnings")),
    ('{"score": 3, "reason": "huge"}', (1.0, "huge")),                    # clipped to [-1, 1]
    ('{"score": "-0.4"}', (-0.4, "")),
    ('{"score": NaN}', (0.0, "unparseable reply")),
    ("Sure! The score is 0.5", (0.0, "unparseable reply")),              # not JSON: no opinion
    ("[1, 2]", (0.0, "unparseable reply")),
])
def test_llama_reply_parsing(reply, expected):
    assert llm.parse_reply(reply) == expected


def test_daily_scores_only_use_headlines_published_before_the_close(monkeypatch):
    """A headline at 20:30 UTC on the 25th (after the 20:00 cutoff) must not count for the 25th,
    only for the 26th. Headlines older than the 3-day window are dropped."""
    heads = pd.DataFrame({"id": ["a", "b", "c", "d"], "symbol": ["NVDA"] * 4,
                          "published_utc": ["2026-11-25 10:00:00", "2026-11-25 20:30:00",
                                            "2026-11-21 10:00:00", "2026-11-25 11:00:00"]})
    scores = pd.DataFrame({"id": ["a", "b", "c", "d"], "symbol": ["NVDA"] * 4,
                           "score": [0.4, -1.0, 0.9, 0.2], "reason": "", "model": "m"})
    monkeypatch.setattr(llm, "load_archive", lambda: heads)
    monkeypatch.setattr(llm, "load_scores", lambda: scores)
    out = llm.daily_llm_scores(pd.DatetimeIndex(["2026-11-25", "2026-11-26"]), ["NVDA", "AAPL"], window_days=3)
    assert out.at[pd.Timestamp("2026-11-25"), "NVDA"] == pytest.approx((0.4 + 0.2) / 2)   # not b, not c
    assert out.at[pd.Timestamp("2026-11-26"), "NVDA"] == pytest.approx((0.4 + 0.2 - 1.0) / 3)
    assert (out["AAPL"] == 0).all()                                      # no news: no opinion
