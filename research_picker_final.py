"""Research: the ONE-TIME honest test of the trading AI on 2022-now, years it has never seen.
(Nothing here trades.)

  python research_picker_final.py

The setting is fixed BEFORE this runs (none qualified under research_picker_choose.py's rule; this is
the only version that traded and added no risk over SPY in 2018-2021: $95.75 vs SPY's $85.96, worst
drop -28.5% like SPY):  calibrated AI + SPY, hold 10 trading days, 1 pick, margin 1%.

It runs exactly as the live bot would: each year is predicted by a model trained only on the years
before it and calibrated on the year just before (picker.calibrate). Compared, same $50, real fee:
  - SPY bought once
  - the dip rule your live bot runs now (5 stocks of $9)
With and without your 20% kill switch. Run it once and don't tune anything on what it shows:
changing the setting after seeing these years would turn them into training data.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from backtest import Costs, run_backtest
from picker import (SpyParkedPicker, calibrate, calm, excess_return, feature_frames, fit, load_wide, predict,
                    risk_units, to_rows, train_rows_before)
from research_daily import round_trips, summarize
from research_picker import limits_for, say
from research_picker_choose import yearly
from research_picker_spy import START_CASH, Z_CLIP
from risk import RiskGuard
from strategy import DipBuyStrategy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "picker_final"
HORIZON, SLOTS, MARGIN = 10, 1, 0.01          # fixed before running (see above)


def main() -> int:
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    split = pd.Timestamp(cfg["out_of_sample_start"])
    costs = Costs(**cfg["costs"])
    d = cfg["daily"]
    invested = d["invested"]
    w = load_wide(cfg)                                          # everything, up to the latest day
    opens, closes, raw, cal = w["opens"], w["closes"], w["raw_closes"], w["calendar"]
    say(f"{closes.shape[1]} stocks, {cal[0].date()} to {cal[-1].date()}; SPY to {w['spy'].index[-1].date()}")
    frames = feature_frames(opens, closes, raw, w["volumes"], w["spy"])
    buyable = w["eligible"] & closes.notna() & calm(raw, frames["vol60"])
    X = to_rows(frames, buyable)
    dates = X.index.get_level_values(0)
    spy_opens = w["spy_opens"].reindex(cal)
    excess = excess_return(opens, spy_opens, HORIZON).stack(future_stack=True).reindex(X.index)
    units = risk_units(frames["vol60"], HORIZON).stack(future_stack=True).reindex(X.index)
    z = excess / units
    known = z.notna().to_numpy()

    years = list(range(split.year, cal[-1].year + 1))
    parts, cal_rows = [], []
    for year in years:
        start, end, val_start = (pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01"),
                                 pd.Timestamp(f"{year - 1}-01-01"))
        before_val = train_rows_before(dates, cal, val_start, HORIZON) & known
        helper = fit(X[before_val], z[before_val], clip=Z_CLIP)
        val = np.asarray(dates >= val_start) & train_rows_before(dates, cal, start, HORIZON) & known
        a, b = calibrate(predict(helper, X[val]) * units[val], excess[val])
        train = train_rows_before(dates, cal, start, HORIZON) & known
        test = np.asarray((dates >= start) & (dates < end))
        p = a + b * predict(fit(X[train], z[train], clip=Z_CLIP), X[test]) * units[test]
        parts.append(p)
        cal_rows.append({"year": year, "shrink_b": b, "shift_a": a})
        say(f"  {year}: trained on {train.sum():,} rows, forecasts x{b:.2f} {a:+.2%}")
    preds = pd.concat(parts).unstack()

    e_opens, e_closes = opens.copy(), closes.copy()
    e_opens["SPY"], e_closes["SPY"] = spy_opens, w["spy"].reindex(cal)
    first = int(cal.searchsorted(split))
    bench = w["spy"].reindex(cal).ffill()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    def replay(name, strat, kill, lead=first, size=invested):
        res = run_backtest(e_opens.iloc[lead:], e_closes.iloc[lead:], strat,
                           RiskGuard(limits_for(cfg, size, kill), []), costs, [], START_CASH, 1,
                           cfg["strategy"]["min_trade_pct"])
        t = res.trades
        eq = res.equity[res.equity.index >= split]
        rt = round_trips(t) if len(t) else pd.DataFrame(columns=["symbol", "pnl"])
        rows.append({**summarize(name, res, bench, split, None), "kill": kill, "end_value": float(res.equity.iloc[-1]),
                     "orders": len(t), "fees_paid": float(t["fee"].sum()) if len(t) else 0.0,
                     "picks": int(((t["symbol"] != "SPY") & (t["side"] == "BUY")).sum()) if len(t) else 0,
                     **{f"y{y}": v for y, v in yearly(eq, START_CASH).items()}})
        tag = name.split(":")[0].replace(" ", "_").lower() + ("" if kill else "_nokill")
        if len(t):
            rt.to_csv(OUT / f"round_trips_{tag}.csv", index=False)
        say(f"  {name}{'' if kill else ' (no kill switch)'}: ${rows[-1]['end_value']:.2f}")

    none = pd.DataFrame(index=cal[first:], columns=[], dtype=float)
    for kill in (True, False):
        replay("SPY bought once", SpyParkedPicker(none, 10, 1, costs, START_CASH, invested), kill)
        replay(f"AI+SPY: hold {HORIZON}d, {SLOTS} pick, margin {MARGIN:.0%}",
               SpyParkedPicker(preds, HORIZON, SLOTS, costs, START_CASH, invested, MARGIN, buyable), kill)
        dip = DipBuyStrategy(d["trend_ma"], d["exit_ma"], d["rsi_days"], d["rsi_buy"], d["slots"], invested,
                             eligible=w["eligible"])
        replay("dip rule (live now): 5 stocks of $9", dip, kill, lead=first - dip.warmup() + 1,
               size=invested / d["slots"])

    yrs = [f"y{y}" for y in years]
    lines = [f"ONE-TIME TEST on unseen years {rows[0]['from']} to {rows[0]['to']}: $50, real fee. "
             f"SPY itself: {rows[0]['spy_per_year']:+.1%} a year, worst drop {rows[0]['spy_worst_drop']:.1%}."]
    for kill in (True, False):
        lines += ["", "WITH your 20% kill switch:" if kill else "WITHOUT the kill switch (research only):",
                  f"{'bot':40s}{'end $':>8s}{'per year':>9s}{'worst drop':>11s}{'orders':>7s}{'picks':>6s}"
                  f"{'fees $':>8s}" + "".join(f"{y[1:]:>8s}" for y in yrs) + "  kill switch"]
        for r in (r for r in rows if r["kill"] == kill):
            lines.append(f"{r['bot']:40s}{r['end_value']:>8.2f}{r['per_year']:>+9.1%}{r['worst_drop']:>11.1%}"
                         f"{r['orders']:>7d}{r['picks']:>6d}{r['fees_paid']:>8.2f}"
                         + "".join(f"{r.get(y, np.nan):>+8.1%}" for y in yrs) + f"  {r['kill_switch']}")
    lines += ["", "Calibration each year (b: how much the forecasts were shrunk):",
              pd.DataFrame(cal_rows).to_string(index=False, float_format=lambda v: f"{v:+.3f}")]
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "report.txt").write_text(text, encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    say(f"Saved to {OUT} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
