"""Tests for risk.py, the risk guard.

Run from the project folder:   .venv\\Scripts\\python -m pytest
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from risk import Order, RiskGuard
from tests.helpers import CRYPTO, DAY, EPS, LIMITS

SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "BTCUSDT", "ETHUSDT"]


def new_guard() -> RiskGuard:
    return RiskGuard(LIMITS, CRYPTO)


# ----------------------------------------------------------------------------- target weights

def test_clamp_weights_always_respects_the_limits():
    rng = np.random.default_rng(0)
    guard = new_guard()
    for _ in range(2000):
        raw = pd.Series(rng.normal(0.2, 0.5, len(SYMBOLS)), index=SYMBOLS)   # some negative, some huge
        raw[rng.random(len(SYMBOLS)) < 0.1] = np.nan
        w = guard.clamp_weights(raw)
        assert (w >= 0).all()                                               # no short selling
        assert (w <= LIMITS.max_position_pct + EPS).all()
        assert w[CRYPTO].sum() <= LIMITS.max_crypto_pct + EPS
        assert w.sum() <= LIMITS.max_gross_exposure + EPS                   # 5% cash, no leverage


# ----------------------------------------------------------------------------- daily loss and kill switch

def test_big_daily_loss_freezes_buys_for_the_next_decision_only():
    guard = new_guard()
    guard.update_equity(DAY, 1000.0)
    guard.update_equity(DAY + pd.Timedelta(days=1), 965.0)                  # -3.5%
    assert guard.buys_frozen
    kept = guard.filter_orders(DAY, [Order("AAA", 5, 10.0), Order("BBB", -5, 10.0)])
    assert [o.symbol for o in kept] == ["BBB"]                              # sells still allowed
    guard.update_equity(DAY + pd.Timedelta(days=2), 966.0)                  # a normal day
    assert not guard.buys_frozen
    assert len(guard.filter_orders(DAY, [Order("AAA", 5, 10.0)])) == 1


def test_kill_switch_fires_at_20_percent_below_the_peak():
    guard = new_guard()
    for n, eq in enumerate([1000.0, 1200.0, 1000.0, 961.0]):               # 961 = 19.9% below 1200
        guard.update_equity(DAY + pd.Timedelta(days=n), eq)
    assert not guard.killed
    guard.update_equity(DAY + pd.Timedelta(days=4), 959.0)                  # 20.1% below
    assert guard.killed
    guard.update_equity(DAY + pd.Timedelta(days=5), 2000.0)                 # a recovery does not undo it
    assert guard.killed


def test_kill_switch_survives_a_restart():
    """Paper trading saves the guard between runs: a killed bot must still be killed after loading."""
    guard = new_guard()
    guard.update_equity(DAY, 1000.0)
    guard.update_equity(DAY + pd.Timedelta(days=1), 700.0)
    saved = json.loads(json.dumps(guard.state()))          # what goes into state.json
    reloaded = new_guard()
    reloaded.load_state(saved)
    assert reloaded.killed
    assert reloaded.filter_orders(DAY, [Order("AAA", 1, 10.0)]) == []       # no buys
    assert len(reloaded.filter_orders(DAY, [Order("AAA", -1, 10.0)])) == 1  # sells still go through


def test_kill_switch_sells_even_tiny_leftovers():
    guard = new_guard()
    guard.killed = True
    kept = guard.filter_orders(DAY, [Order("AAA", -0.3, 10.0)])            # a $3 position
    assert len(kept) == 1


# ----------------------------------------------------------------------------- single orders

def test_fat_finger_order_is_shrunk_to_the_cap():
    kept = new_guard().filter_orders(DAY, [Order("AAA", 100, 250.0)])      # $25,000
    assert len(kept) == 1
    assert kept[0].value == pytest.approx(LIMITS.max_order_value)


def test_orders_with_bad_prices_are_rejected():
    orders = [Order("AAA", 1, float("nan")), Order("BBB", 1, 0.0), Order("CCC", float("inf"), 10.0)]
    assert new_guard().filter_orders(DAY, orders) == []


def test_tiny_orders_are_skipped():
    assert new_guard().filter_orders(DAY, [Order("AAA", 0.4, 10.0)]) == []   # $4 < $5 minimum


def test_order_count_cap_keeps_sells_first():
    orders = [Order(f"B{i}", 1, 10.0) for i in range(8)] + [Order(f"S{i}", -1, 10.0) for i in range(4)]
    kept = new_guard().filter_orders(DAY, orders)
    assert len(kept) == LIMITS.max_orders_per_day
    assert sum(1 for o in kept if not o.is_buy) == 4


# ----------------------------------------------------------------------------- final check on a rebalance

def planned(holdings: dict, orders: list[Order]) -> dict:
    after = dict(holdings)
    for o in orders:
        after[o.symbol] = after.get(o.symbol, 0.0) + o.qty * o.ref_price
    return after


def test_fit_to_limits_trims_elsewhere_when_a_leftover_is_too_small_to_sell():
    """BTC $3 + ETH $200 = 20.3% crypto. Selling the $3 of BTC would be refused (under the $5
    minimum), so the guard must take the extra from ETH instead."""
    guard = new_guard()
    holdings = {"BTCUSDT": 3.0, "ETHUSDT": 200.0}
    prices = {"BTCUSDT": 100.0, "ETHUSDT": 100.0}
    orders = [Order("BTCUSDT", -0.03, 100.0)]
    out = guard.filter_orders(DAY, guard.fit_to_limits(DAY, orders, holdings, prices, 1000.0))
    after = planned(holdings, out)
    assert after["BTCUSDT"] + after["ETHUSDT"] <= LIMITS.max_crypto_pct * 1000.0 * (1 + EPS)


def test_fit_to_limits_always_leaves_a_legal_account():
    """Random holdings (some over their caps) and random orders. Whatever comes in, the account
    the approved orders leave behind must obey every limit. Sells may only grow, buys only shrink."""
    rng = np.random.default_rng(1)
    guard = new_guard()
    equity = 1000.0
    prices = {s: 10.0 for s in SYMBOLS}
    tested = 0
    for _ in range(3000):
        holdings = {s: float(v) for s, v in zip(SYMBOLS, rng.uniform(5, 400, len(SYMBOLS)))
                    if rng.random() < 0.6}
        if sum(holdings.values()) > equity:                                  # cash can't be negative
            continue
        sells = [Order(s, -rng.uniform(0, v) / 10.0, 10.0) for s, v in holdings.items() if rng.random() < 0.3]
        buys = [Order(s, rng.uniform(1, 400) / 10.0, 10.0) for s in SYMBOLS if rng.random() < 0.5]
        out = guard.fit_to_limits(DAY, sells + buys, holdings, prices, equity)
        tested += 1

        qty_in = {o.symbol: o.qty for o in sells + buys}
        for o in out:
            if o.is_buy:
                assert o.qty <= qty_in[o.symbol] * (1 + EPS)                 # buys never grow
            else:
                assert o.qty <= qty_in.get(o.symbol, 0.0) + EPS             # sells never shrink
        after = planned(holdings, out)
        assert all(v >= -EPS for v in after.values())                       # never sell more than held
        assert all(v <= LIMITS.max_position_pct * equity * (1 + EPS) for v in after.values())
        assert sum(after.get(s, 0.0) for s in CRYPTO) <= LIMITS.max_crypto_pct * equity * (1 + EPS)
        assert sum(after.values()) <= LIMITS.max_gross_exposure * equity * (1 + EPS)
    assert tested > 1000
