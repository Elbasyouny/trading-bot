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

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    stocks, crypto, bench_sym = cfg["stocks"], cfg["crypto"], cfg["benchmark"]
    to_load = stocks + ([bench_sym] if bench_sym not in stocks + crypto else [])

    if args.demo:
        opens, closes = make_demo_prices(to_load, crypto, start=cfg["start_date"])
    else:
        opens, closes = load_prices(to_load, crypto, cfg["start_date"], refresh=args.refresh)

    universe = stocks + crypto
    sc = cfg["strategy"]

    def new_strategy() -> TrendMomentumStrategy:
        return TrendMomentumStrategy(sc["fast_ma"], sc["slow_ma"], sc["momentum_lookback"],
                                     sc["vol_lookback"], sc["llm_weight"])

    def simulate(first_row: int = 0):
        """A brand-new bot (new account, new risk guard) that gets prices from row `first_row` on."""
        guard = RiskGuard(RiskLimits(**cfg["risk"]), crypto)
        return run_backtest(opens[universe].iloc[first_row:], closes[universe].iloc[first_row:],
                            new_strategy(), guard, Costs(**cfg["costs"]), crypto, cfg["start_cash"],
                            sc["rebalance_every"], sc["min_trade_pct"])

    def with_benchmark(result):
        """The bot's account value from the first day it could trade, and buy & hold over the same days."""
        eq = result.equity[result.equity.index >= result.start_date]
        bench_px = closes[bench_sym].ffill().reindex(eq.index)
        return eq, cfg["start_cash"] * bench_px / bench_px.iloc[0]

    split = pd.Timestamp(cfg["out_of_sample_start"])
    result = simulate()
    equity, bench = with_benchmark(result)

    # The kill switch stops a bot for good (until you restart it). If it fires during the in-sample
    # years, the run above sits in cash for the whole out-of-sample period, which says nothing about
    # how the strategy does on new data. So also start a fresh bot, with the same rules and settings,
    # on the first out-of-sample day. It only sees the history it needs to warm up (200 days).
    split_row = int(closes.index.searchsorted(split))
    fresh = simulate(max(split_row - new_strategy().warmup() + 1, 0))
    fresh_eq, fresh_bench = with_benchmark(fresh)

    def kill_note(res, name: str) -> str:
        kills = [d for d, m in res.risk_events if m.startswith("KILL SWITCH")]
        if not kills:
            return f"{name}: kill switch never fired."
        return (f"{name}: KILL SWITCH fired on {pd.Timestamp(kills[0]).date()}. It sold everything the "
                f"next day and held only cash after that.")

    report = []
    if args.demo:
        report.append("*** DEMO MODE: fake prices. These numbers mean nothing about real markets. ***\n")
    report.append(scorecard("FULL PERIOD (one bot running the whole time)", equity, bench))
    report.append(scorecard("IN-SAMPLE (tune settings using only this part)",
                            equity[equity.index < split], bench[bench.index < split]))
    report.append(scorecard("OUT-OF-SAMPLE, same bot (carries on from the in-sample years)",
                            equity[equity.index >= split], bench[bench.index >= split]))
    report.append(scorecard("OUT-OF-SAMPLE, FRESH START (the honest test, don't tune on it)",
                            fresh_eq, fresh_bench))
    report.append(kill_note(result, "Full-period bot"))
    report.append(kill_note(fresh, "Fresh-start bot"))
    report.append(f"\nFull-period bot: ${cfg['start_cash']:,.0f} -> ${equity.iloc[-1]:,.2f}   "
                  f"(buy & hold: ${bench.iloc[-1]:,.2f})   trades: {len(result.trades)}   "
                  f"fees: ${result.total_fees:,.2f}")
    report.append(f"Fresh-start bot: ${cfg['start_cash']:,.0f} -> ${fresh_eq.iloc[-1]:,.2f}   "
                  f"(buy & hold: ${fresh_bench.iloc[-1]:,.2f})   trades: {len(fresh.trades)}   "
                  f"fees: ${fresh.total_fees:,.2f}")
    for res, name in [(result, "Full-period bot"), (fresh, "Fresh-start bot")]:
        if res.risk_events:
            report.append(f"\n{name}: risk guard events ({len(res.risk_events)}), latest 10:")
            for d, msg in res.risk_events[-10:]:
                report.append(f"  {pd.Timestamp(d).date()}  {msg}")
    text = "\n".join(report)
    print(text)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "report.txt").write_text(text, encoding="utf-8")
    pd.DataFrame({"bot": equity, "buy_and_hold": bench,
                  "bot_fresh_start_oos": fresh_eq, "buy_and_hold_oos": fresh_bench}).to_csv(RESULTS_DIR / "equity.csv")
    result.trades.to_csv(RESULTS_DIR / "trades.csv", index=False)
    fresh.trades.to_csv(RESULTS_DIR / "trades_fresh_start_oos.csv", index=False)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 10), gridspec_kw={"height_ratios": [3, 2, 1.3]})
    ax1.plot(equity.index, equity, label="Bot (one bot, whole period)", linewidth=1.6)
    ax1.plot(bench.index, bench, label=f"Buy & hold {bench_sym}", linewidth=1.2, alpha=0.8)
    ax1.axvline(split, color="grey", linestyle="--", linewidth=1)
    ax1.text(split, ax1.get_ylim()[1], " out-of-sample →", va="top", fontsize=9, color="grey")
    ax1.set_ylabel("Account value ($)")
    ax1.set_title("DEMO DATA - not real" if args.demo else "Backtest: full period")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(fresh_eq.index, fresh_eq, label="Bot (fresh start)", linewidth=1.6)
    ax2.plot(fresh_bench.index, fresh_bench, label=f"Buy & hold {bench_sym}", linewidth=1.2, alpha=0.8)
    ax2.set_ylabel("Account value ($)")
    ax2.set_title(f"Out-of-sample, fresh start on {fresh_eq.index[0].date()}")
    ax2.legend()
    ax2.grid(alpha=0.3)
    for series, label in [(equity, "Bot (whole period)"), (bench, "Buy & hold"), (fresh_eq, "Bot (fresh start)")]:
        ax3.plot(series.index, (series / series.cummax() - 1) * 100, label=label, linewidth=1)
    ax3.set_ylabel("Drawdown (%)")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "equity.png", dpi=120)
    print(f"\nSaved report, trades and chart to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
