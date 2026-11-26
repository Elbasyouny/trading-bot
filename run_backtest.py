"""Run the backtest and write a report to the results/ folder.

  python run_backtest.py --demo     # fake prices, no internet: checks everything works
  python run_backtest.py            # real prices (downloads on first run)
  python run_backtest.py --refresh  # re-download prices
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from backtest import Costs, performance, run_backtest
from data import load_prices, make_demo_prices
from risk import RiskGuard, RiskLimits
from strategy import TrendMomentumStrategy

RESULTS_DIR = Path(__file__).parent / "results"


def fmt(name: str, value: float) -> str:
    if "Sharpe" in name:
        return f"{value:6.2f}"
    return f"{value:7.1%}"


def scorecard(title: str, strat: pd.Series, bench: pd.Series) -> str:
    s, b = performance(strat), performance(bench)
    if not s:
        return f"{title}: not enough data\n"
    lines = [f"{title}  ({strat.index[0].date()} to {strat.index[-1].date()})",
             f"  {'':42s}{'Bot':>8s}{'Buy & hold':>12s}"]
    for k in s:
        lines.append(f"  {k:42s}{fmt(k, s[k]):>8s}{fmt(k, b.get(k, float('nan'))):>12s}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--demo", action="store_true", help="use fake prices (no internet needed)")
    ap.add_argument("--refresh", action="store_true", help="re-download price data")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    stocks, crypto, bench_sym = cfg["stocks"], cfg["crypto"], cfg["benchmark"]
    to_load = stocks + ([bench_sym] if bench_sym not in stocks + crypto else [])

    if args.demo:
        opens, closes = make_demo_prices(to_load, crypto, start=cfg["start_date"])
    else:
        opens, closes = load_prices(to_load, crypto, cfg["start_date"], refresh=args.refresh)

    universe = stocks + crypto
    sc = cfg["strategy"]
    strategy = TrendMomentumStrategy(sc["fast_ma"], sc["slow_ma"], sc["momentum_lookback"],
                                     sc["vol_lookback"], sc["llm_weight"])
    guard = RiskGuard(RiskLimits(**cfg["risk"]), crypto)
    result = run_backtest(opens[universe], closes[universe], strategy, guard, Costs(**cfg["costs"]),
                          crypto, cfg["start_cash"], sc["rebalance_every"], sc["min_trade_pct"])

    # Compare from the first day the bot could trade.
    equity = result.equity[result.equity.index >= result.start_date]
    bench_px = closes[bench_sym].ffill().reindex(equity.index)
    bench = cfg["start_cash"] * bench_px / bench_px.iloc[0]
    split = pd.Timestamp(cfg["out_of_sample_start"])

    report = []
    if args.demo:
        report.append("*** DEMO MODE: fake prices. These numbers mean nothing about real markets. ***\n")
    report.append(scorecard("FULL PERIOD", equity, bench))
    report.append(scorecard("IN-SAMPLE (tune settings using only this part)",
                            equity[equity.index < split], bench[bench.index < split]))
    report.append(scorecard("OUT-OF-SAMPLE (the honest test, don't tune on it)",
                            equity[equity.index >= split], bench[bench.index >= split]))
    report.append(f"Final account value: ${equity.iloc[-1]:,.2f}   (buy & hold: ${bench.iloc[-1]:,.2f})")
    report.append(f"Trades: {len(result.trades)}   Total fees paid: ${result.total_fees:,.2f}")
    if result.risk_events:
        report.append(f"\nRisk guard events ({len(result.risk_events)}), latest 10:")
        for d, msg in result.risk_events[-10:]:
            report.append(f"  {pd.Timestamp(d).date()}  {msg}")
    text = "\n".join(report)
    print(text)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "report.txt").write_text(text, encoding="utf-8")
    pd.DataFrame({"bot": equity, "buy_and_hold": bench}).to_csv(RESULTS_DIR / "equity.csv")
    result.trades.to_csv(RESULTS_DIR / "trades.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(equity.index, equity, label="Bot", linewidth=1.6)
    ax1.plot(bench.index, bench, label=f"Buy & hold {bench_sym}", linewidth=1.2, alpha=0.8)
    ax1.axvline(split, color="grey", linestyle="--", linewidth=1)
    ax1.text(split, ax1.get_ylim()[1], " out-of-sample →", va="top", fontsize=9, color="grey")
    ax1.set_ylabel("Account value ($)")
    ax1.set_title("DEMO DATA - not real" if args.demo else "Backtest")
    ax1.legend()
    ax1.grid(alpha=0.3)
    for series, label in [(equity, "Bot"), (bench, "Buy & hold")]:
        ax2.plot(series.index, (series / series.cummax() - 1) * 100, label=label, linewidth=1)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "equity.png", dpi=120)
    print(f"\nSaved report, trades and chart to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
