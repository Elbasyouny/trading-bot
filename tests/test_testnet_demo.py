"""Test for testnet_demo.py: the 1-minute demo loop, with a fake broker (no network)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import live_trade as lt
import testnet_demo as demo
from risk import RiskLimits

CRYPTO = ["BTCUSDT", "ETHUSDT"]


class FakeTestnet:
    has_stocks = False

    def __init__(self):
        self.price = {"BTCUSDT": 60_000.0, "ETHUSDT": 1_700.0}
        self.cash, self.wallet = 10_000.0, {}

    def min_notional(self, s):
        return 5.0

    def can_trade(self, s, side):
        return True

    def snapshot(self):
        return lt.Snapshot(dict(self.price), self.cash, 0.0, {s: self.wallet.get(s, 0.0) for s in self.price})

    def buy(self, s, usd, snap):
        q = usd / self.price[s]
        self.wallet[s] = self.wallet.get(s, 0.0) + q
        self.cash -= usd
        return lt.Fill(s, "BUY", q, usd, 0.0, "FILLED", "b", self.price[s])

    def sell(self, s, qty):
        self.wallet[s] -= qty
        self.cash += qty * self.price[s]
        return lt.Fill(s, "SELL", qty, qty * self.price[s], 0.0, "FILLED", "s", self.price[s])


def test_demo_buys_in_an_uptrend_sells_in_a_downtrend_and_ends_in_cash():
    broker = FakeTestnet()
    rng = np.random.default_rng(3)
    path = {s: [p] for s, p in broker.price.items()}
    minute = [0]

    def closes():
        minute[0] += 1
        step = 0.002 if minute[0] <= 15 else -0.004          # 15 minutes up, then down
        for s in CRYPTO:
            path[s].append(path[s][-1] * (1 + step + rng.normal(0, 0.0005)))
            broker.price[s] = path[s][-1]
        n = 60
        hist = {s: (list(np.linspace(path[s][0] * 0.97, path[s][0], n)) + path[s][1:])[-n:] for s in CRYPTO}
        return pd.DataFrame(hist, index=pd.date_range("2026-11-26 10:00", periods=n, freq="min"))

    res = demo.run_demo(broker, closes, minutes=40, budget=1000.0, limits=RiskLimits(), crypto=CRYPTO,
                        wait=lambda: None, log=lambda m: None)
    sides = [f["side"] for f in res["fills"]]
    assert "BUY" in sides and "SELL" in sides
    assert all(broker.wallet.get(s, 0.0) < 1e-12 for s in CRYPTO)          # everything sold at the end
    for r in res["rows"]:
        assert r["in_crypto"] <= 0.20 * r["equity"] + 1e-6                  # the 20% crypto cap held
    assert abs(res["end_equity"] - (1000.0 + (broker.cash - 10_000.0))) < 1e-6
    text = demo.report(res, CRYPTO)
    assert "P&L" in text and "Trades:" in text
