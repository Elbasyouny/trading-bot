"""Research: calibrate the picker (version 2) and CHOOSE ONE setting. ONLY 2015-2021. (Nothing here trades.)

  python research_picker_choose.py

Calibration (picker.calibrate): for each test year Y, a helper model trained on the years before
Y-1 predicts year Y-1 (only rows whose outcome was known before Y). Comparing its favorite picks'
predicted and real gains over SPY gives how much to shrink the forecasts; the real model (trained
on everything before Y) then has its year-Y forecasts shrunk the same way. Nothing from year Y or
later is used to calibrate year Y.

THE SELECTION RULE, written down before running this (so the luckiest setting can't just win):
  Among the 12 settings (hold 10/20/40 days x 1/2 picks x margin 0%/1%), replayed without the
  kill switch over 2018-2021 with $50 and the real fee, a setting qualifies only if
    1. it beat "SPY bought once" in at least 3 of the 4 years, and
    2. its picks still made money without its single best pick (no one-trade wonders).
  The chosen setting is the qualifier with the highest median yearly lead over SPY; a tie goes to
  the smaller worst drop. If none qualifies, the answer is: hold SPY, the AI isn't trusted yet.
The kill switch is left out of the choice because it stops every version, even SPY bought once,
in March 2020; its results are shown too. 2022-now is never loaded: it's for the one final test.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from backtest import Costs, run_backtest
from picker import (SpyParkedPicker, calibrate, calm, excess_return, feature_frames, fit, load_wide, predict,
                    risk_units, round_trip_hurdle, to_rows, train_rows_before)
from research_daily import round_trips, summarize
from research_picker import limits_for, say
from research_picker_spy import HORIZONS, MARGINS, SLOTS, START_CASH, TEST_YEARS, Z_CLIP
from risk import RiskGuard

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "picker_choose"


def yearly(eq: pd.Series, start_value: float) -> pd.Series:
    ends = eq.groupby(eq.index.year).last()
    return ends / ends.shift(1).fillna(start_value) - 1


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
    spy_opens = w["spy_opens"].reindex(cal)
    e_opens, e_closes = opens.copy(), closes.copy()
    e_opens["SPY"], e_closes["SPY"] = spy_opens, w["spy"].reindex(cal)
    test_start = pd.Timestamp(f"{TEST_YEARS[0]}-01-01")
    first = int(cal.searchsorted(test_start))
    bench = w["spy"].reindex(cal).ffill()
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"{closes.shape[1]} stocks, {len(X):,} calm stock-days, {cal[0].date()} to {cal[-1].date()}")

    rows, cal_rows = [], []

    def replay(name, strat, kill, setting):
        res = run_backtest(e_opens.iloc[first:], e_closes.iloc[first:], strat,
                           RiskGuard(limits_for(cfg, invested, kill), []), costs, [], START_CASH, 1,
                           cfg["strategy"]["min_trade_pct"])
        t = res.trades
        rt = round_trips(t) if len(t) else pd.DataFrame(columns=["symbol", "pnl"])
        picks = rt[rt["symbol"] != "SPY"]
        eq = res.equity[res.equity.index >= test_start]
        rows.append({**summarize(name, res, bench, test_start, split), **setting, "kill": kill,
                     "end_value": float(res.equity.iloc[-1]), "orders": len(t),
                     "picks": int(((t["symbol"] != "SPY") & (t["side"] == "BUY")).sum()) if len(t) else 0,
                     "pick_pnl": float(picks["pnl"].sum()) if len(picks) else 0.0,
                     "pick_pnl_without_best": float(picks["pnl"].sum() - picks["pnl"].max()) if len(picks) else 0.0,
                     **{f"y{y}": v for y, v in yearly(eq, START_CASH).items()}})
        say(f"  {name}{'' if kill else ' (no kill switch)'}: ${rows[-1]['end_value']:.2f}, "
            f"{rows[-1]['picks']} picks")

    none = pd.DataFrame(index=cal[first:], columns=[], dtype=float)
    for kill in (False, True):
        replay("SPY bought once", SpyParkedPicker(none, 10, 1, costs, START_CASH, invested), kill,
               {"horizon": 0, "slots": 0, "margin": 0.0})

    for h in HORIZONS:
        excess = excess_return(opens, spy_opens, h).stack(future_stack=True).reindex(X.index)
        units = risk_units(frames["vol60"], h).stack(future_stack=True).reindex(X.index)
        z = excess / units
        known = z.notna().to_numpy()
        parts = []
        for year in TEST_YEARS:
            start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
            val_start = pd.Timestamp(f"{year - 1}-01-01")
            helper = fit(X[train_rows_before(dates, cal, val_start, h) & known],
                         z[train_rows_before(dates, cal, val_start, h) & known], clip=Z_CLIP)
            val = np.asarray(dates >= val_start) & train_rows_before(dates, cal, start, h) & known
            a, b = calibrate(predict(helper, X[val]) * units[val], excess[val])
            train = train_rows_before(dates, cal, start, h) & known
            test = np.asarray((dates >= start) & (dates < end))
            raw_pred = predict(fit(X[train], z[train], clip=Z_CLIP), X[test]) * units[test]
            p = a + b * raw_pred
            parts.append(p)
            top = pd.DataFrame({"p": p, "y": excess[test]}).dropna()
            top = top.loc[top.groupby(level=0)["p"].idxmax()]
            hurdle = 2 * round_trip_hurdle(costs, START_CASH * invested)
            cal_rows.append({"horizon": h, "year": year, "shrink_b": b, "shift_a": a,
                             "top_pick_predicted": top["p"].mean(), "top_pick_real": top["y"].mean(),
                             "days_top_pick_clears_cost": float((top["p"] > hurdle).mean())})
            say(f"  hold {h:>2}d, {year}: forecasts x{b:.2f} {a:+.2%}; favorite predicted {top['p'].mean():+.2%}, "
                f"real {top['y'].mean():+.2%} over SPY; clears the 1.9% cost on {(top['p'] > hurdle).mean():.0%} of days")
        preds = pd.concat(parts).unstack()
        for kill in (False, True):
            for slots in SLOTS:
                for margin in MARGINS:
                    name = f"AI+SPY: hold {h}d, {slots} pick{'s' if slots > 1 else ''}, margin {margin:.0%}"
                    strat = SpyParkedPicker(preds, h, slots, costs, START_CASH, invested, margin, buyable)
                    replay(name, strat, kill, {"horizon": h, "slots": slots, "margin": margin})

    df = pd.DataFrame(rows)
    years = [f"y{y}" for y in TEST_YEARS]
    spy = df[(df["bot"] == "SPY bought once") & ~df["kill"]].iloc[0]
    ai = df[(df["bot"] != "SPY bought once") & ~df["kill"]].copy()
    lead = ai[years].sub(spy[years].astype(float).to_numpy(), axis=1)
    ai["years_beaten"] = (lead > 0).sum(axis=1)
    ai["median_lead"] = lead.median(axis=1)
    ai["qualifies"] = (ai["years_beaten"] >= 3) & (ai["pick_pnl_without_best"] > 0)
    winners = ai[ai["qualifies"]].sort_values(["median_lead", "worst_drop"], ascending=[False, False])
    chosen = winners.iloc[0] if len(winners) else None

    lines = [f"Calibrated picker, walk-forward 2018-2021 (inside 2015-2021), ${START_CASH:.0f}, real fee, no kill switch.",
             "", f"{'bot':40s}{'end $':>8s}{'worst drop':>11s}{'picks':>6s}" + "".join(f"{y[1:]:>8s}" for y in years)
             + f"{'beat SPY':>9s}{'median lead':>12s}{'w/o best $':>11s}  qualifies"]
    lines.append(f"{'SPY bought once':40s}{spy['end_value']:>8.2f}{spy['worst_drop']:>11.1%}{0:>6d}"
                 + "".join(f"{spy[y]:>+8.1%}" for y in years))
    for _, r in ai.iterrows():
        lines.append(f"{r['bot']:40s}{r['end_value']:>8.2f}{r['worst_drop']:>11.1%}{r['picks']:>6d}"
                     + "".join(f"{r[y]:>+8.1%}" for y in years)
                     + f"{r['years_beaten']:>6d}/4{r['median_lead']:>+12.1%}{r['pick_pnl_without_best']:>+11.2f}  "
                     + ("YES" if r["qualifies"] else "no"))
    lines += ["", "With your 20% kill switch (for information; not used to choose):"]
    for _, r in df[df["kill"]].iterrows():
        lines.append(f"  {r['bot']:40s}${r['end_value']:>7.2f}  stopped {r['kill_switch'] or 'never'}")
    lines += ["", "Calibration (b: how much forecasts were shrunk; favorite = the stock it liked best each day):",
              pd.DataFrame(cal_rows).to_string(index=False, float_format=lambda v: f"{v:+.3f}"), ""]
    if chosen is None:
        lines.append("CHOSEN: none qualifies. Hold SPY; the AI isn't trusted yet.")
        choice = {"chosen": None}
    else:
        lines.append(f"CHOSEN: {chosen['bot']} (beat SPY in {chosen['years_beaten']} of 4 years, median lead "
                     f"{chosen['median_lead']:+.1%} a year, ${chosen['end_value']:.2f} from $50, worst drop "
                     f"{chosen['worst_drop']:.1%})")
        choice = {"chosen": {"horizon": int(chosen["horizon"]), "slots": int(chosen["slots"]),
                             "margin": float(chosen["margin"])}}
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    (OUT / "choice.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    df.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration.csv", index=False)
    say(f"Saved to {OUT} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
