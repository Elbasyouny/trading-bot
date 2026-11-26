"""Tests for data.py (no internet needed)."""
from __future__ import annotations

import pandas as pd
import pytest

import data


def test_download_is_retried_after_a_hiccup(monkeypatch):
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("No data returned")       # what Yahoo does when it's rate-limiting
        return "prices"

    assert data._with_retries(flaky, "SPY") == "prices"
    assert len(calls) == 3


def test_download_gives_up_after_four_tries(monkeypatch):
    waits = []
    monkeypatch.setattr(data.time, "sleep", waits.append)
    with pytest.raises(RuntimeError, match="after 4 tries"):
        data._with_retries(lambda: 1 / 0, "SPY")
    assert waits == [15, 60, 180]                            # about 4 minutes in all


def test_raw_and_adjusted_prices():
    """Yahoo's Close is adjusted for splits only; Adj Close also for dividends. The backtest's
    adjusted open is Open x (Adj Close / Close), which is exactly what yfinance's auto_adjust does."""
    df = pd.DataFrame({"Open": [100.0, 102.0], "Close": [101.0, 103.0], "Adj Close": [99.0, 103.0],
                       "Dividends": [0.0, 2.0], "Stock Splits": [0.0, 0.0]},
                      index=pd.to_datetime(["2025-09-18", "2025-09-19"]))
    cols = data._split_columns(df)
    assert cols["raw_opens"].tolist() == [100.0, 102.0]
    assert cols["raw_closes"].tolist() == [101.0, 103.0]
    assert cols["closes"].tolist() == [99.0, 103.0]
    assert cols["opens"].tolist() == pytest.approx([100.0 * 99 / 101, 102.0])
    assert cols["dividends"].tolist() == [0.0, 2.0]


def test_crypto_and_old_caches_without_adj_close():
    df = pd.DataFrame({"Open": [1.0], "Close": [2.0]}, index=pd.to_datetime(["2025-01-02"]))
    cols = data._split_columns(df)
    assert cols["opens"].tolist() == cols["raw_opens"].tolist() == [1.0]
    assert cols["closes"].tolist() == cols["raw_closes"].tolist() == [2.0]
    assert cols["dividends"].tolist() == cols["splits"].tolist() == [0.0]
