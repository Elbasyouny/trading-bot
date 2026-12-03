"""Research: the trade-picker AI, version 2: risk-aware and parked in SPY. ONLY 2015-2021. (Nothing here trades.)

  python research_picker_spy.py

What changed from version 1 (research_picker.py), all decided BEFORE running this:
  - It learns how much each stock beats SPY over the holding period, per unit of the stock's risk
    (its typical move over those days), so a wild stock's lucky jump counts for less.
  - Only calm stocks are learned from and bought: $5+ and a typical daily move of 3% or less
    (picker.MIN_PRICE, picker.MAX_DAILY_VOL). No lottery tickets.
  - Money that isn't in a pick sits in SPY, not cash. A pick must be expected to beat SPY by more
    than leaving SPY and coming back costs (4 orders: about 1.9% on $45), plus 0% or 1% more.
Walk-forward as in version 1: each test year 2018-2021 is predicted by a model trained only on
earlier years. Settings tried: hold 10, 20 or 40 trading days; 1 or 2 picks; margin 0% or 1%.
Baseline: SPY bought once with the same $50, fee and risk guard. 2022-now is never loaded.

Research only: SPY at 90% of the account needs risk.max_position_pct raised, here and ONLY here.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from backtest import Costs, run_backtest
from picker import (FEATURES, SpyParkedPicker, calm, excess_return, feature_frames, fit, load_wide, predict,
                    risk_units, round_trip_hurdle, to_rows, train_rows_before)
from research_daily import round_trips, summarize
from research_picker import limits_for, quality, say
from risk import RiskGuard

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "picker_spy"
START_CASH = 50.0
TEST_YEARS = [2018, 2019, 2020, 2021]
HORIZONS = [10, 20, 40]
SLOTS = [1, 2]
MARGINS = [0.0, 0.01]
Z_CLIP = 3.0               # labels in risk units: capped at 3 typical moves either way


def main() -> int:
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    split = pd.Timestamp(cfg["out_of_sample_start"])
    costs = Costs(**cfg["costs"])
    invested = cfg["daily"]["invested"]
    w = load_wide(cfg, before=split)                            # nothing from 2022 on is loaded
    opens, closes, raw, cal = w["opens"], w["closes"], w["raw_closes"], w["calendar"]
    frames = feature_frames(opens, closes, raw, w["volumes"], w["spy"])
    buyable = w["eligible"] & closes.notna() & calm(raw, frames["vol60"])
    X = to_rows(frames, buyable)
    dates = X.index.get_level_values(0)
    say(f"{closes.shape[1]} stocks, {cal[0].date()} to {cal[-1].date()}; {len(X):,} calm stock-days "
        f"({buyable.sum().sum() / max((w['eligible'] & closes.notna()).sum().sum(), 1):.0%} of all), "
        f"{len(FEATURES)} features")

    spy_opens = w["spy_opens"].reindex(cal)
    e_opens, e_closes = opens.copy(), closes.copy()             # the engine can also trade SPY
    e_opens["SPY"], e_closes["SPY"] = spy_opens, w["spy"].reindex(cal)
    test_start = pd.Timestamp(f"{TEST_YEARS[0]}-01-01")
    first = int(cal.searchsorted(test_start))
    bench = w["spy"].reindex(cal).ffill()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, qual = [], []

    def replay(name, strat, kill, tag):
        res = run_backtest(e_opens.iloc[first:], e_closes.iloc[first:], strat,
                           RiskGuard(limits_for(cfg, invested, kill), []), costs, [], START_CASH, 1,
                           cfg["strategy"]["min_trade_pct"])
        t = res.trades
        picks = t[t["symbol"] != "SPY"] if len(t) else t
        rows.append({**summarize(name, res, bench, test_start, split), "kill": kill,
                     "end_value": float(res.equity.iloc[-1]), "orders": len(t),
                     "pick_buys": int((picks["side"] == "BUY").sum()) if len(picks) else 0})
        if len(t):
            round_trips(t).to_csv(OUT / f"round_trips_{tag}{'' if kill else '_nokill'}.csv", index=False)
        say(f"  {name}{'' if kill else ' (no kill switch)'}: ${rows[-1]['end_value']:.2f}, {len(t)} orders, "
            f"{rows[-1]['pick_buys']} picks")

    for kill in (True, False):                                  # the baseline: SPY bought once
        none = pd.DataFrame(index=cal[first:], columns=[], dtype=float)
        replay("SPY bought once", SpyParkedPicker(none, 10, 1, costs, START_CASH, invested), kill, "spy_only")

    for h in HORIZONS:
        excess = excess_return(opens, spy_opens, h).stack(future_stack=True).reindex(X.index)
        units = risk_units(frames["vol60"], h).stack(future_stack=True).reindex(X.index)
        z = excess / units
        parts = []
        for year in TEST_YEARS:
            start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
            train = train_rows_before(dates, cal, start, h) & z.notna().to_numpy()
            test = np.asarray((dates >= start) & (dates < end))
            model = fit(X[train], z[train], clip=Z_CLIP)
            p = predict(model, X[test]) * units[test]          # back from risk units to "% more than SPY"
            parts.append(p)
            q = quality(p, excess[test], 2 * round_trip_hurdle(costs, START_CASH * invested))
            qual.append({"horizon": h, "year": year, "trained_on": int(train.sum()), **q})
            say(f"  hold {h:>2} days, test {year}: rank corr {q['rank_corr']:+.3f}, top pick beat SPY by "
                f"{q['avg_top_pick']:+.2%} (all calm stocks {q['avg_all']:+.2%}); top pick over the cost on "
                f"{q['top_pick_above_cost']:.0%} of days")
        preds = pd.concat(parts).unstack()
        for kill in (True, False):
            for slots in SLOTS:
                for margin in MARGINS:
                    name = f"AI+SPY: hold {h}d, {slots} pick{'s' if slots > 1 else ''}, margin {margin:.0%}"
                    strat = SpyParkedPicker(preds, h, slots, costs, START_CASH, invested, margin, buyable)
                    replay(name, strat, kill, f"h{h}_s{slots}_m{int(margin * 100)}")

    r0 = rows[0]
    lines = [f"Walk-forward test years {r0['from']} to {r0['to']} (all inside 2015-2021), start ${START_CASH:.0f}, "
             f"real fee; money not in a pick sits in SPY. SPY: {r0['spy_per_year']:+.1%} a year, worst drop "
             f"{r0['spy_worst_drop']:.1%}."]
    for kill in (True, False):
        lines += ["", "WITH your 20% kill switch:" if kill else
                  "WITHOUT the kill switch (research only: how each bot did over all 4 years):",
                  f"{'bot':40s}{'per year':>9s}{'end $':>8s}{'worst drop':>11s}{'orders':>7s}{'picks':>6s}"
                  f"{'win %':>7s}{'fees $':>8s}  kill switch"]
        for r in (r for r in rows if r["kill"] == kill):
            lines.append(f"{r['bot']:40s}{r['per_year']:>+9.1%}{r['end_value']:>8.2f}{r['worst_drop']:>11.1%}"
                         f"{r['orders']:>7d}{r['pick_buys']:>6d}{r['winning_trades']:>7.0%}{r['fees']:>8.2f}  "
                         f"{r['kill_switch']}")
    qd = pd.DataFrame(qual)
    lines += ["", "Prediction quality on unseen test years (gains are OVER SPY per holding period, before costs;",
              "rank corr 0 = no skill; the top pick is the calm stock the model liked best each day):",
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
