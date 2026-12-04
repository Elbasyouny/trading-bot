"""Research: the daily dip-buying rule with Binance's REAL stock fee, at $50. (Nothing here trades.)

  python research_fees.py

Binance charges at least $0.17 per stock order (config.yaml costs). Earlier research assumed $0,
which hides the problem of a small account: 5 slots of $9 pay 3.8% in fees per buy + sell.
This replays the same textbook rule (strategy.DipBuyStrategy) on the ~500-stock universe with
$50, holding at most 5, 3, 2 or 1 stocks, to see what the fee does and whether fewer, bigger
trades help.

ONLY 2015-2021 (in-sample): the data is cut before config.yaml's out_of_sample_start, so the
2022-now years stay unseen for the final, honest test of whatever we build on this.

Research only: positions over 25% need risk.max_position_pct raised, here and ONLY here. Your real
risk limits don't change. Wide-universe results are too optimistic (survivorship bias, see docs/DETAILS.md).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from backtest import Costs, run_backtest
from data import load_market
from research_daily import round_trips, summarize, wide_market
from risk import RiskGuard, RiskLimits
from strategy import DipBuyStrategy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "fees"
START_CASH = 50.0


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    split = pd.Timestamp(cfg["out_of_sample_start"])
    opens, closes, eligible, pool = wide_market(cfg)
    keep = closes.index < split                                  # never look at 2022 on
    opens, closes, eligible = opens[keep], closes[keep], eligible[eligible.index < split]
    bench = load_market(["SPY"], [], cfg["start_date"]).closes["SPY"].reindex(closes.index).ffill()
    print(f"{len(pool)} stocks + {len(cfg['crypto'])} crypto, {closes.index[0].date()} to "
          f"{closes.index[-1].date()} (in-sample only), ${START_CASH:,.0f}", flush=True)

    real = Costs(**cfg["costs"])
    free = replace(real, stock_commission=0.0, stock_fee_pct=0.0)
    d = cfg["daily"]
    runs = [("5 stocks of $9, fee $0 (old research)", 5, free),
            ("5 stocks of $9, real fee (live now)", 5, real),
            ("3 stocks of $15, real fee", 3, real),
            ("2 stocks of $22, real fee", 2, real),
            ("1 stock of $45, real fee", 1, real)]
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    for name, slots, costs in runs:
        size = d["invested"] / slots
        limits = RiskLimits(**{**cfg["risk"], "max_position_pct": max(cfg["risk"]["max_position_pct"], size + 0.01)})
        strat = DipBuyStrategy(d["trend_ma"], d["exit_ma"], d["rsi_days"], d["rsi_buy"], slots, d["invested"],
                               eligible=eligible)
        res = run_backtest(opens, closes, strat, RiskGuard(limits, cfg["crypto"]), costs, cfg["crypto"],
                           START_CASH, 1, cfg["strategy"]["min_trade_pct"])
        r = summarize(name, res, bench, closes.index[0], split)
        r["fees_vs_start"] = r["fees"] / START_CASH
        r["end_value"] = float(res.equity.iloc[-1])
        rows.append(r)
        tag = f"{slots}slots_{'free' if costs is free else 'real'}"
        res.trades.to_csv(OUT / f"trades_{tag}.csv", index=False)
        round_trips(res.trades).to_csv(OUT / f"round_trips_{tag}.csv", index=False)
        print(f"  {name}: done ({len(res.trades)} orders)", flush=True)

    lines = [f"In-sample {rows[0]['from']} to {rows[0]['to']}, start ${START_CASH:,.0f}. "
             f"SPY: {rows[0]['spy_per_year']:+.1%} a year, worst drop {rows[0]['spy_worst_drop']:.1%}.", "",
             f"{'bot':40s}{'per year':>9s}{'end $':>8s}{'worst drop':>11s}{'trades/wk':>10s}{'win %':>7s}"
             f"{'avg trade':>10s}{'fees $':>8s}  kill switch"]
    for r in rows:
        lines.append(f"{r['bot']:40s}{r['per_year']:>+9.1%}{r['end_value']:>8.2f}{r['worst_drop']:>11.1%}"
                     f"{r['trades_per_week']:>10.1f}{r['winning_trades']:>7.0%}{r['avg_trade']:>+10.2%}"
                     f"{r['fees']:>8.2f}  {r['kill_switch']}")
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    print(f"\nSaved to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
