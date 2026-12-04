"""The trade-picker AI for the live bot ("AI+SPY"): set live.strategy: ai_spy in config.yaml.

It runs the one setting that was tested once on the unseen years 2022-now (research_picker_final.py,
docs/DETAILS.md): the money waits in SPY (the S&P 500); the AI buys ONE stock only when it expects it to beat
SPY over the next 10 trading days by more than 4 orders' fees plus 1%; it holds it 10 trading days,
then keeps it only while it still expects it to beat SPY. Settings: ai_spy in config.yaml.

Once per trading day, deciding at a US session's close (the first live run after it):
  1. The year's model, made exactly like the test made it: the first time it decides a day of
     year Y, it trains on every calm stock-day whose 10-day outcome was known before Y began, and
     calibrates on year Y-1 with a helper model trained before Y-1 (picker.calibrate). About a
     minute, once a year; saved in live/ai_spy/ and reused all year.
  2. A forecast for every stock it may pick that day (the ~500-stock pool, $5+, calm: picker.calm):
     how much more than SPY it should make over the next 10 trading days.
  3. picker.SpyParkedPicker turns the forecasts into target weights. The live bot's engine and
     risk guard turn those into orders, like for every other strategy.
The day each holding was bought is kept in the live state ("ai_entry"), so the 10-day hold works
across runs. A holding without a recorded day (bought before the switch to AI+SPY) counts as bought
on the first AI+SPY day: held 10 trading days, then kept only while the AI expects it to beat SPY.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from engine import Costs
from picker import (Z_CLIP, SpyParkedPicker, calibrate, calm, excess_return, feature_frames, fit, load_wide, predict,
                    risk_units, to_rows, train_rows_before)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "live" / "ai_spy"
PARK = "SPY"
RECENT_DAYS = 400       # today's features need ~250 days of history; 400 gives room to spare


class NotReady(Exception):
    """Today's forecasts can't be made (e.g. the decision day's prices are missing). Nothing is sent."""


def year_rows(dates: pd.Index, calendar: pd.DatetimeIndex, year: int, horizon: int,
              known: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which stock-days train the helper model (outcome known before year-1), calibrate it (year-1,
    outcome known before `year`) and train the year's model (outcome known before `year`)."""
    start, val_start = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year - 1}-01-01")
    helper = train_rows_before(dates, calendar, val_start, horizon) & known
    train = train_rows_before(dates, calendar, start, horizon) & known
    val = np.asarray(dates >= val_start) & train
    return helper, val, train


def train_year(w: dict, year: int, horizon: int, log=print) -> dict:
    """The model the one-time test used for `year` (research_picker_final.py), with its calibration:
    a forecast is a + b x (model's prediction) x (the stock's typical move over `horizon` days)."""
    opens, closes, raw, cal = w["opens"], w["closes"], w["raw_closes"], w["calendar"]
    frames = feature_frames(opens, closes, raw, w["volumes"], w["spy"])
    buyable = w["eligible"] & closes.notna() & calm(raw, frames["vol60"])
    X = to_rows(frames, buyable)
    dates = X.index.get_level_values(0)
    excess = excess_return(opens, w["spy_opens"].reindex(cal), horizon).stack(future_stack=True).reindex(X.index)
    units = risk_units(frames["vol60"], horizon).stack(future_stack=True).reindex(X.index)
    z = excess / units
    helper_rows, val, train = year_rows(dates, cal, year, horizon, z.notna().to_numpy())
    if helper_rows.sum() == 0 or train.sum() == 0:
        raise NotReady(f"Not enough price history to train the AI for {year}.")
    helper = fit(X[helper_rows], z[helper_rows], clip=Z_CLIP)
    a, b = calibrate(predict(helper, X[val]) * units[val], excess[val])
    model = fit(X[train], z[train], clip=Z_CLIP)
    log(f"  AI for {year}: trained on {int(train.sum()):,} stock-days, forecasts x{b:.2f} {a:+.2%}")
    return {"year": year, "horizon": horizon, "a": float(a), "b": float(b), "rows": int(train.sum()),
            "last_known_day": str(dates[train].max().date()), "model": model}


def year_model(cfg: dict, w: dict, year: int, folder: Path = MODEL_DIR, log=print, train=train_year) -> dict:
    """The model for deciding days of `year`: trained once (about a minute), then loaded from
    `folder`. Trained again if scikit-learn was updated (an old saved model may not load right)."""
    import joblib
    import sklearn
    horizon = int(cfg["ai_spy"]["horizon"])
    path = folder / f"model_{year}_h{horizon}.joblib"
    if path.exists():
        m = joblib.load(path)
        if m.get("sklearn") == sklearn.__version__:
            return m
        log(f"scikit-learn changed since the {year} model was saved: training it again.")
    log(f"Training the AI for {year} (once a year, about a minute) ...")
    m = train(w, year, horizon, log)
    m.update(sklearn=sklearn.__version__, trained_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"))
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(m, path)
    facts = {k: v for k, v in m.items() if k != "model"}
    (folder / f"model_{year}_h{horizon}.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    return m


def forecast_day(w: dict, day: pd.Timestamp, m: dict, horizon: int) -> pd.Series:
    """Each stock it may pick on `day` -> forecast gain over SPY in the next `horizon` trading days,
    from prices up to `day`'s close. Best first."""
    keep = w["calendar"][max(w["calendar"].get_loc(day) - RECENT_DAYS, 0): w["calendar"].get_loc(day) + 1]
    cut = lambda t: t.reindex(keep)                                   # noqa: E731
    frames = feature_frames(cut(w["opens"]), cut(w["closes"]), cut(w["raw_closes"]), cut(w["volumes"]), w["spy"])
    ok = (cut(w["eligible"]).fillna(False).astype(bool) & cut(w["closes"]).notna()
          & calm(cut(w["raw_closes"]), frames["vol60"])).loc[[day]]
    X = to_rows({k: v.loc[[day]] for k, v in frames.items()}, ok)
    if X.empty:
        return pd.Series(dtype=float)
    symbols = X.index.get_level_values(1)
    units = risk_units(frames["vol60"], horizon).loc[day].reindex(symbols).to_numpy()
    p = m["a"] + m["b"] * predict(m["model"], X).to_numpy() * units
    return pd.Series(p, index=symbols).sort_values(ascending=False)


def forecasts_for(cfg: dict, day, folder: Path = MODEL_DIR, log=print) -> tuple[pd.Series, dict]:
    """Today's forecasts (see forecast_day) and the facts about the model that made them."""
    from universe import POOL_JSON, update_history
    day = pd.Timestamp(day)
    pool = json.loads(POOL_JSON.read_text(encoding="utf-8"))
    # live_trade.py has already brought the rest of the pool up to `day` (add_pool), but not the pool
    # stocks that are also in config.yaml's own list (AAPL, MSFT, ...): their files in data/universe/.
    update_history([s for s in pool if s in cfg["stocks"]], day, log=log)
    w = load_wide(cfg)
    if day not in w["calendar"] or not np.isfinite(w["spy"].get(day, np.nan)):
        raise NotReady(f"The prices for {day.date()} aren't all in yet (stock pool or SPY): no AI forecasts.")
    horizon = int(cfg["ai_spy"]["horizon"])
    m = year_model(cfg, w, day.year, folder, log)
    return forecast_day(w, day, m, horizon), {k: v for k, v in m.items() if k != "model"}


def make_strategy(cfg: dict, calendar: pd.DatetimeIndex, day, forecasts: pd.Series, entries: dict,
                  equity: float, columns) -> SpyParkedPicker:
    """The tested SpyParkedPicker for one live decision on `day`. entries: symbol -> the day it was
    bought (decision day, from the live state), so holding days are counted on the trading calendar."""
    s, day = cfg["ai_spy"], pd.Timestamp(day)
    first = min([pd.Timestamp(d) for d in entries.values()] + [day])
    idx = calendar[(calendar >= first) & (calendar <= day)]
    preds = pd.DataFrame(np.nan, index=idx, columns=list(columns))
    preds.loc[day] = forecasts.reindex(preds.columns)
    strat = SpyParkedPicker(preds, int(s["horizon"]), int(s["slots"]), Costs(**cfg["costs"]), equity,
                            float(s["invested"]), float(s["margin"]), park=PARK)
    strat.entry = {sym: int(idx.searchsorted(pd.Timestamp(d))) for sym, d in entries.items()}
    return strat


def entries_after(strat: SpyParkedPicker) -> dict:
    """symbol -> buy day, after a decision: new picks get today; picks kept past their 10 days restart."""
    return {s: str(strat.preds.index[i].date()) for s, i in strat.entry.items()}


def summary(info: dict, forecasts: pd.Series, strat: SpyParkedPicker, top: int = 3) -> list[str]:
    """What the AI saw today, for the plan text and the log."""
    lines = [f"  AI+SPY: model for {info['year']}, trained on {info['rows']:,} stock-days whose outcome was known "
             f"before {info['year']} (calibration: forecasts x{info['b']:.2f} {info['a']:+.2%}).",
             f"  {len(forecasts)} calm stocks have a forecast; a pick must beat SPY by more than {strat.hurdle:.1%} "
             f"over {strat.horizon} trading days (4 orders' fees + {strat.margin:.0%})."]
    if len(forecasts):
        lines.append("  Best forecasts today: " + ", ".join(f"{s} {p:+.1%}" for s, p in forecasts.head(top).items()))
    return lines


def reasons(strat: SpyParkedPicker, forecasts: pd.Series, orders) -> dict:
    """Why each order, in words."""
    out, now = {}, len(strat.preds.index) - 1
    picking = any(o.is_buy and o.symbol != PARK for o in orders)
    for o in orders:
        s, p = o.symbol, forecasts.get(o.symbol, np.nan)
        if s == PARK:
            out[s] = ("Money that isn't in a pick waits in SPY (the S&P 500)." if o.is_buy
                      else "Selling SPY to pay for the AI's pick." if picking
                      else "Trimming SPY to stay within the limits.")
        elif o.is_buy:
            out[s] = (f"AI expects it to make {p:+.1%} more than SPY over the next {strat.horizon} trading days; "
                      f"the bar is {strat.hurdle:.1%}.")
        else:
            held = now - strat.entry[s] if s in strat.entry else None
            days = f"Held {held} trading days; " if held is not None else ""
            out[s] = days + (f"the AI no longer expects it to beat SPY ({p:+.1%})." if np.isfinite(p)
                             else "no forecast for it today (under $5 or not calm), so it isn't kept.")
    return out
