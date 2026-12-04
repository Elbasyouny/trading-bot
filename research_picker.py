"""Research: train the trade-picker AI (picker.py) and trade its picks. ONLY 2015-2021. (Nothing here trades.)

  python research_picker.py

Walk-forward ("train on the past, test on the next year"): for each test year 2018, 2019, 2020 and
2021 the model is trained on the earlier years only (labels that ended before the test year began),
then predicts every day of the test year. The four years of predictions are then traded with $50,
Binance's real fee and the same risk guard, from 2018-01-02 to 2021-12-31.

Settings tried: holding 5, 10 or 20 trading days; 1 or 2 stocks at a time; buy only if the
predicted gain beats the round-trip cost by 0% or 1% more. The best of these is chosen on these
years; 2022-now is cut off before anything is loaded and stays unseen for the final test.

Research only: positions over 25% need risk.max_position_pct raised, here and ONLY here.
Wide-universe results are too optimistic (survivorship bias, see docs/DETAILS.md).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from backtest import Costs, run_backtest
from picker import (FEATURES, PickerStrategy, feature_frames, fit, forward_return, load_wide, predict,
                    round_trip_hurdle, to_rows, train_rows_before)
from research_daily import round_trips, summarize
from risk import RiskGuard, RiskLimits
from strategy import DipBuyStrategy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "picker"
START_CASH = 50.0
TEST_YEARS = [2018, 2019, 2020, 2021]
HORIZONS = [5, 10, 20]
SLOTS = [1, 2]
MARGINS = [0.0, 0.01]


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def limits_for(cfg: dict, size: float, kill: bool = True) -> RiskLimits:
    """Your risk limits, with bigger positions allowed. kill=False (research only, never for trading):
    no kill switch, to see how a bot did over all 4 years instead of only until its first 20% drop."""
    return RiskLimits(**{**cfg["risk"], "max_position_pct": max(cfg["risk"]["max_position_pct"], size + 0.01),
                         **({} if kill else {"max_drawdown_kill_pct": 1.0})})


def quality(pred: pd.Series, actual: pd.Series, hurdle: float) -> dict:
    """How good were the predictions on days the model had never seen?"""
    df = pd.DataFrame({"p": pred, "y": actual}).dropna()
    by_day = df.groupby(level=0)
    ic = by_day.apply(lambda g: g["p"].rank().corr(g["y"].rank()) if len(g) > 10 else np.nan).mean()
    top = df.loc[by_day["p"].idxmax()]                          # the single best-looking stock each day
    above = top[top["p"] > hurdle]
    return {"rank_corr": ic, "avg_all": df["y"].mean(), "avg_top_pick": top["y"].mean(),
            "top_pick_above_cost": len(above) / max(len(top), 1),
            "avg_top_pick_above_cost": above["y"].mean() if len(above) else np.nan,
            "win_top_pick_above_cost": (above["y"] > hurdle).mean() if len(above) else np.nan}


def main() -> int:
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    split = pd.Timestamp(cfg["out_of_sample_start"])
    costs = Costs(**cfg["costs"])
    d = cfg["daily"]
    w = load_wide(cfg, before=split)                            # nothing from 2022 on is loaded
    opens, closes, eligible, cal = w["opens"], w["closes"], w["eligible"], w["calendar"]
    say(f"{closes.shape[1]} stocks, {cal[0].date()} to {cal[-1].date()} (in-sample only)")
    frames = feature_frames(opens, closes, w["raw_closes"], w["volumes"], w["spy"])
    X = to_rows(frames, eligible & closes.notna())
    dates = X.index.get_level_values(0)
    say(f"{len(X):,} stock-days to learn from, {len(FEATURES)} features each")

    test_start = pd.Timestamp(f"{TEST_YEARS[0]}-01-01")
    first = int(cal.searchsorted(test_start))
    bench = w["spy"].reindex(cal).ffill()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, qual = [], []

    for h in HORIZONS:
        y = forward_return(opens, h).stack(future_stack=True).reindex(X.index)
        parts = []
        for year in TEST_YEARS:
            start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
            train = train_rows_before(dates, cal, start, h) & y.notna().to_numpy()
            test = np.asarray((dates >= start) & (dates < end))
            model = fit(X[train], y[train])
            p = predict(model, X[test])
            parts.append(p)
            q = quality(p, y[test], round_trip_hurdle(costs, START_CASH * d["invested"]))
            qual.append({"horizon": h, "year": year, "trained_on": int(train.sum()), **q})
            say(f"  hold {h:>2} days, test {year}: trained on {train.sum():,} rows; rank corr {q['rank_corr']:+.3f}, "
                f"top pick {q['avg_top_pick']:+.2%} vs all {q['avg_all']:+.2%}")
        preds = pd.concat(parts).unstack()
        for kill in (True, False):
            for slots in SLOTS:
                for margin in MARGINS:
                    name = f"AI: hold {h}d, {slots} stock{'s' if slots > 1 else ''}, margin {margin:.0%}"
                    size = d["invested"] / slots
                    strat = PickerStrategy(preds, h, slots, costs, START_CASH, d["invested"], margin, eligible)
                    res = run_backtest(opens.iloc[first:], closes.iloc[first:], strat,
                                       RiskGuard(limits_for(cfg, size, kill), []), costs, [], START_CASH, 1,
                                       cfg["strategy"]["min_trade_pct"])
                    rows.append({**summarize(name, res, bench, test_start, split), "kill": kill,
                                 "end_value": float(res.equity.iloc[-1]), "orders": len(res.trades),
                                 "hurdle": strat.hurdle})
                    tag = f"h{h}_s{slots}_m{int(margin * 100)}{'' if kill else '_nokill'}"
                    round_trips(res.trades).to_csv(OUT / f"round_trips_{tag}.csv", index=False)
                    say(f"  {name}{'' if kill else ' (no kill switch)'}: ${rows[-1]['end_value']:.2f}, "
                        f"{len(res.trades)} orders")

    for kill in (True, False):
        for slots in (5, 1):                                    # the plain rule, same years, same $50
            name = f"plain dip rule, {slots} stock{'s' if slots > 1 else ''}"
            size = d["invested"] / slots
            strat = DipBuyStrategy(d["trend_ma"], d["exit_ma"], d["rsi_days"], d["rsi_buy"], slots, d["invested"],
                                   eligible=eligible)
            lead = first - strat.warmup() + 1                   # its 200-day warm-up ends on the first test day
            res = run_backtest(opens.iloc[lead:], closes.iloc[lead:], strat,
                               RiskGuard(limits_for(cfg, size, kill), []), costs, [], START_CASH, 1,
                               cfg["strategy"]["min_trade_pct"])
            rows.append({**summarize(name, res, bench, test_start, split), "kill": kill,
                         "end_value": float(res.equity.iloc[-1]), "orders": len(res.trades), "hurdle": np.nan})
            say(f"  {name}{'' if kill else ' (no kill switch)'}: ${rows[-1]['end_value']:.2f}")

    r0 = rows[0]
    lines = [f"Walk-forward test years {r0['from']} to {r0['to']} (all inside 2015-2021), start ${START_CASH:.0f}, "
             f"real fee. SPY: {r0['spy_per_year']:+.1%} a year, worst drop {r0['spy_worst_drop']:.1%}."]
    for kill in (True, False):
        lines += ["", "WITH your 20% kill switch:" if kill else
                  "WITHOUT the kill switch (research only: how each bot did over all 4 years):",
                  f"{'bot':36s}{'per year':>9s}{'end $':>8s}{'worst drop':>11s}{'orders':>7s}{'win %':>7s}"
                  f"{'avg trade':>10s}{'fees $':>8s}  kill switch"]
        for r in (r for r in rows if r["kill"] == kill):
            lines.append(f"{r['bot']:36s}{r['per_year']:>+9.1%}{r['end_value']:>8.2f}{r['worst_drop']:>11.1%}"
                         f"{r['orders']:>7d}{r['winning_trades']:>7.0%}{r['avg_trade']:>+10.2%}{r['fees']:>8.2f}  "
                         f"{r['kill_switch']}")
    qd = pd.DataFrame(qual)
    lines += ["", "Prediction quality on unseen test years (rank corr: 0 = no skill; the top pick is the one",
              "stock the model liked best each day; returns are per holding period, before costs):",
              qd.to_string(index=False, float_format=lambda v: f"{v:+.3f}")]
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    qd.to_csv(OUT / "quality.csv", index=False)
    say(f"Saved to {OUT} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
