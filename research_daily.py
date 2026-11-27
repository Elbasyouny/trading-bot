"""Research: would a DAILY bot have done better than the weekly one? (Nothing here trades.)

  python research_daily.py            # your 9 symbols
  python research_daily.py --wide     # also the wider Binance universe (run universe.py first)

Compares, on the same days and with the same costs and risk limits:
  - weekly: the current trend + momentum bot (rebalances every 5 trading days)
  - daily:  DipBuyStrategy (buy sharp dips in uptrends, sell the bounce), decides every day
  - buy & hold SPY
Settings are the textbook ones, fixed BEFORE running this. Per the project rules they must not be
changed because of the out-of-sample (2022 on) numbers.

Wide-universe results are too optimistic: the list holds only stocks that still exist and trade a
lot TODAY (failed companies are missing; that's "survivorship bias"). Dip buying is hurt most by
the stocks that kept falling, and those are exactly the ones missing. Paper trading is the honest test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from backtest import Costs, performance, run_backtest
from data import _split_columns, load_market
from risk import RiskGuard, RiskLimits
from strategy import DipBuyStrategy, TrendMomentumStrategy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "daily"
MIN_PRICE = 1.0                 # wide universe: no stocks under $1 (they get delisted, spreads are huge)
MIN_DOLLAR_VOLUME = 10e6        # and only ones trading at least $10 million a day (60-day median)


def round_trips(trades: pd.DataFrame) -> pd.DataFrame:
    """Pair each buy with its sells: one row per finished trade, with its profit in dollars and %."""
    out, open_pos = [], {}
    for t in trades.sort_values("date", kind="stable").itertuples():
        p = open_pos.setdefault(t.symbol, {"qty": 0.0, "cost": 0.0, "start": t.date})
        if t.side == "BUY":
            if p["qty"] <= 1e-12:
                p.update(qty=0.0, cost=0.0, start=t.date)
            p["qty"] += t.qty
            p["cost"] += t.value + t.fee
        else:
            frac = min(t.qty / p["qty"], 1.0) if p["qty"] > 0 else 1.0
            cost = p["cost"] * frac
            out.append({"symbol": t.symbol, "bought": p["start"], "sold": t.date, "cost": cost,
                        "pnl": t.value - t.fee - cost})
            p["qty"] -= t.qty
            p["cost"] -= cost
    rt = pd.DataFrame(out)
    if len(rt):
        rt["pnl_pct"] = rt["pnl"] / rt["cost"].where(rt["cost"] > 0)
        rt["days_held"] = (pd.to_datetime(rt["sold"]) - pd.to_datetime(rt["bought"])).dt.days
    return rt


def summarize(name: str, res, bench: pd.Series, start: pd.Timestamp, end: pd.Timestamp | None) -> dict:
    eq = res.equity[(res.equity.index >= max(start, res.start_date))]
    if end is not None:
        eq = eq[eq.index < end]
    b = bench.reindex(eq.index).ffill()
    p, pb = performance(eq), performance(b)
    t = res.trades
    if len(t):
        t = t[(pd.to_datetime(t["date"]) >= eq.index[0]) & (pd.to_datetime(t["date"]) <= eq.index[-1])]
    rt = round_trips(res.trades)
    if len(rt):
        rt = rt[(pd.to_datetime(rt["sold"]) >= eq.index[0]) & (pd.to_datetime(rt["sold"]) <= eq.index[-1])]
    weeks = max(len(eq) / 5, 1)
    daily = eq.pct_change().dropna()
    return {"bot": name, "from": eq.index[0].date(), "to": eq.index[-1].date(),
            "total": p.get("Total return"), "per_year": p.get("CAGR (compound annual growth rate)"),
            "worst_drop": p.get("Max drawdown (worst drop from a peak)"),
            "sharpe": p.get("Sharpe ratio (return per unit of risk)"),
            "spy_total": pb.get("Total return"), "spy_per_year": pb.get("CAGR (compound annual growth rate)"),
            "spy_worst_drop": pb.get("Max drawdown (worst drop from a peak)"),
            "trades": len(t), "trades_per_week": len(t) / weeks,
            "finished_trades": len(rt), "winning_trades": float((rt["pnl"] > 0).mean()) if len(rt) else np.nan,
            "avg_trade": float(rt["pnl_pct"].mean()) if len(rt) else np.nan,
            "avg_days_held": float(rt["days_held"].mean()) if len(rt) else np.nan,
            "up_days": float((daily > 0).mean()), "flat_days": float((daily == 0).mean()),
            "fees": float(t["fee"].sum()) if len(t) else 0.0,
            "days_with_trades": (t["date"].nunique() / len(eq)) if len(t) else 0.0,
            "kill_switch": next((str(pd.Timestamp(d).date()) for d, m in res.risk_events
                                 if m.startswith("KILL SWITCH") and eq.index[0] <= pd.Timestamp(d) <= eq.index[-1]), "")}


def wide_market(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Opens, closes and the may-buy table for the wider universe (pool from universe.py) + crypto."""
    from universe import UNIVERSE_DIR, load_history
    pool = json.loads((UNIVERSE_DIR / "pool.json").read_text(encoding="utf-8"))
    frames = load_history(pool)
    crypto = load_market([], cfg["crypto"], cfg["start_date"])
    cal = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
    cal = cal[cal >= pd.Timestamp(cfg["start_date"])]
    parts = {s: _split_columns(f) for s, f in frames.items()}
    opens = pd.DataFrame({s: p["opens"] for s, p in parts.items()}).reindex(cal)
    closes = pd.DataFrame({s: p["closes"] for s, p in parts.items()}).reindex(cal)
    raw = pd.DataFrame({s: p["raw_closes"] for s, p in parts.items()}).reindex(cal)
    dollar_vol = pd.DataFrame({s: f["Close"] * f["Volume"] for s, f in frames.items()}).reindex(cal)
    eligible = (raw >= MIN_PRICE) & (dollar_vol.rolling(60, min_periods=40).median() >= MIN_DOLLAR_VOLUME)
    for c in cfg["crypto"]:
        opens[c] = crypto.opens[c].reindex(cal)
        closes[c] = crypto.closes[c].reindex(cal)
        eligible[c] = closes[c].notna()
    return opens, closes, eligible, list(frames)


def run_all(label: str, opens, closes, crypto, cfg, strategies: dict, bench: pd.Series, costs: Costs) -> list[dict]:
    split = pd.Timestamp(cfg["out_of_sample_start"])
    rows = []
    for name, (make, every) in strategies.items():
        def sim(first_row=0):
            return run_backtest(opens.iloc[first_row:], closes.iloc[first_row:], make(),
                                RiskGuard(RiskLimits(**cfg["risk"]), crypto), costs, crypto, cfg["start_cash"],
                                every, cfg["strategy"]["min_trade_pct"])
        full = sim()
        split_row = int(closes.index.searchsorted(split))
        fresh = sim(max(split_row - make().warmup() + 1, 0))
        rows.append({"universe": label, "period": "in-sample 2015-2021", **summarize(name, full, bench, closes.index[0], split)})
        rows.append({"universe": label, "period": "out-of-sample 2022-now (fresh start)",
                     **summarize(name, fresh, bench, split, None)})
        OUT.mkdir(parents=True, exist_ok=True)
        full.trades.to_csv(OUT / f"trades_{label}_{name}.csv", index=False)
        round_trips(full.trades).to_csv(OUT / f"round_trips_{label}_{name}.csv", index=False)
        print(f"  {label} / {name}: done ({len(full.trades)} trades)", flush=True)
    return rows


def table(rows: list[dict]) -> str:
    lines = []
    for period in dict.fromkeys(r["period"] for r in rows):
        lines.append(f"\n=== {period} ===")
        lines.append(f"{'universe / bot':34s}{'per year':>9s}{'worst drop':>11s}{'trades/wk':>10s}"
                     f"{'win %':>7s}{'avg trade':>10s}{'up days':>8s}{'SPY/yr':>8s}{'SPY drop':>9s}")
        for r in rows:
            if r["period"] != period:
                continue
            lines.append(f"{r['universe'] + ' / ' + r['bot']:34s}{r['per_year']:>9.1%}{r['worst_drop']:>11.1%}"
                         f"{r['trades_per_week']:>10.1f}{r['winning_trades']:>7.0%}{r['avg_trade']:>10.2%}"
                         f"{r['up_days']:>8.0%}{r['spy_per_year']:>8.1%}{r['spy_worst_drop']:>9.1%}"
                         + (f"  KILL SWITCH {r['kill_switch']}" if r["kill_switch"] else ""))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Backtest a daily bot against the weekly one (research only).")
    ap.add_argument("--wide", action="store_true", help="also test the wider Binance universe")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    sc, crypto = cfg["strategy"], cfg["crypto"]
    costs = Costs(**cfg["costs"])
    m = load_market(cfg["stocks"], crypto, cfg["start_date"])
    bench = m.closes["SPY"]

    weekly = (lambda: TrendMomentumStrategy(sc["fast_ma"], sc["slow_ma"], sc["momentum_lookback"],
                                            sc["vol_lookback"], 0.0), sc["rebalance_every"])
    daily = (lambda: DipBuyStrategy(), 1)
    rows = run_all("9 symbols", m.opens, m.closes, crypto, cfg, {"weekly": weekly, "daily": daily}, bench, costs)

    if args.wide:
        opens, closes, eligible, pool = wide_market(cfg)
        print(f"Wide universe: {len(pool)} stocks + {len(crypto)} crypto", flush=True)
        wide_daily = (lambda: DipBuyStrategy(eligible=eligible), 1)
        rows += run_all(f"{len(pool)} stocks", opens, closes, crypto, cfg, {"daily": wide_daily},
                        bench.reindex(closes.index).ffill(), costs)
        double = Costs(stock_commission=0.0, stock_slippage_pct=2 * costs.stock_slippage_pct,
                       crypto_fee_pct=costs.crypto_fee_pct, crypto_slippage_pct=2 * costs.crypto_slippage_pct)
        rows += run_all(f"{len(pool)} stocks 2x costs", opens, closes, crypto, cfg, {"daily": wide_daily},
                        bench.reindex(closes.index).ffill(), double)

    text = table(rows)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    print(f"\nSaved to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
