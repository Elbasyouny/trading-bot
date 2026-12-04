"""The trade-picker AI: a model trained only on trading data, for one job.

Every trading day, for every stock it may buy, it predicts how much the stock will gain over the
next `horizon` trading days (bought at tomorrow's open, sold at the open `horizon` days later).
It learns that from past days only: what each stock looked like at a close (the FEATURES below)
and what it did next (the label). The trading rule then buys only when the predicted gain beats
Binance's fee and slippage with room to spare, because at $50 the fee is the biggest enemy.

The model is scikit-learn's HistGradientBoostingRegressor: a few hundred small decision trees,
each one correcting the mistakes of the ones before ("gradient boosting"). Its settings are fixed
in MODEL_SETTINGS and deliberately cautious (small trees, many examples per leaf) so it learns
broad patterns instead of memorizing the past.

No peeking: a feature for day T uses prices up to T's close only (the tests check this), and a
model that is tested on year Y is trained only on days whose label ended before Y started.

Version 2 (research_picker_spy.py): learns the gain OVER SPY per unit of the stock's risk, only
calm stocks (calm()), and SpyParkedPicker keeps the money in SPY instead of cash between picks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine import Costs

FEATURES = [
    "r1", "r5", "r20", "r60", "r120", "r250",        # return over the last N trading days
    "rsi2", "rsi14",                                  # RSI (relative strength index), 0-100
    "d_ma5", "d_ma20", "d_ma50", "d_ma200",          # how far the close is above/below its N-day average
    "vol20", "vol60",                                 # volatility: typical daily move over N days
    "from_high", "from_low",                          # distance from the 1-year high and low
    "gap",                                            # today's open vs yesterday's close
    "log_dollar_vol", "volume_ratio",                 # how much it trades, and today vs usual
    "rank_r5", "rank_r20", "rank_r60",                # the same returns ranked against all stocks (0-1)
    "spy_r5", "spy_r20", "spy_d_ma200", "spy_vol20",  # the whole market (SPY)
    "breadth",                                        # share of stocks above their 200-day average
]
MODEL_SETTINGS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=1000,
                      l2_regularization=1.0, early_stopping=False, random_state=0)
LABEL_CLIP = 0.30          # a +80% takeover jump teaches little: training labels are capped at +-30%
Z_CLIP = 3.0               # version 2 labels are in risk units: capped at 3 typical moves either way


def rsi_all(closes: pd.DataFrame, days: int) -> pd.DataFrame:
    """RSI for every day (the same Wilder smoothing as strategy.rsi, which gives only the last day)."""
    change = closes.diff()
    up = change.clip(lower=0).ewm(alpha=1 / days, adjust=False).mean()
    down = (-change.clip(upper=0)).ewm(alpha=1 / days, adjust=False).mean()
    out = 100 - 100 / (1 + up / down.replace(0, np.nan))
    return out.where(down > 0, 100.0).where(up + down > 0, 50.0).where(closes.notna())


def feature_frames(opens: pd.DataFrame, closes: pd.DataFrame, raw_closes: pd.DataFrame,
                   volumes: pd.DataFrame, spy: pd.Series) -> dict[str, pd.DataFrame]:
    """Each feature as a dates x symbols table. Day T's row uses data up to T's close only.
    opens/closes: adjusted for dividends and splits; raw_closes/volumes: as traded (for dollar volume)."""
    f = {}
    ret = closes.pct_change(fill_method=None)
    for n in (1, 5, 20, 60, 120, 250):
        f[f"r{n}"] = closes / closes.shift(n) - 1
    f["rsi2"], f["rsi14"] = rsi_all(closes, 2), rsi_all(closes, 14)
    for n in (5, 20, 50, 200):
        f[f"d_ma{n}"] = closes / closes.rolling(n, min_periods=n).mean() - 1
    f["vol20"] = ret.rolling(20, min_periods=15).std()
    f["vol60"] = ret.rolling(60, min_periods=45).std()
    f["from_high"] = closes / closes.rolling(250, min_periods=200).max() - 1
    f["from_low"] = closes / closes.rolling(250, min_periods=200).min() - 1
    f["gap"] = opens / closes.shift(1) - 1
    dollar = (raw_closes * volumes).rolling(20, min_periods=15).mean()
    f["log_dollar_vol"] = np.log(dollar.where(dollar > 0))
    f["volume_ratio"] = volumes.rolling(5, min_periods=5).mean() / volumes.rolling(60, min_periods=45).mean()
    for n in (5, 20, 60):
        f[f"rank_r{n}"] = f[f"r{n}"].rank(axis=1, pct=True)
    spy = spy.reindex(closes.index)
    market = {"spy_r5": spy / spy.shift(5) - 1, "spy_r20": spy / spy.shift(20) - 1,
              "spy_d_ma200": spy / spy.rolling(200, min_periods=200).mean() - 1,
              "spy_vol20": spy.pct_change(fill_method=None).rolling(20, min_periods=15).std(),
              "breadth": (f["d_ma200"] > 0).astype(float).where(f["d_ma200"].notna()).mean(axis=1)}
    for name, s in market.items():
        f[name] = pd.DataFrame(np.repeat(s.to_numpy()[:, None], closes.shape[1], axis=1),
                               index=closes.index, columns=closes.columns)
    return {k: f[k] for k in FEATURES}


def forward_return(opens: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """The label for day T: bought at T+1's open, sold at the open `horizon` trading days later."""
    return opens.shift(-(horizon + 1)) / opens.shift(-1) - 1


# Lottery-ticket filter, fixed BEFORE any test (not tuned): the first AI's profits came from a few
# huge jumps in very jumpy stocks, the kind that also go to zero (and are missing from our list).
MIN_PRICE = 5.0            # dollars: no cheap, speculative stocks
MAX_DAILY_VOL = 0.03       # typical daily move (60-day volatility) at most 3%, about 48% a year


def calm(raw_closes: pd.DataFrame, vol60: pd.DataFrame) -> pd.DataFrame:
    """True where a stock is calm enough to pick: $5+ and a typical daily move of 3% or less."""
    return (raw_closes >= MIN_PRICE) & (vol60 <= MAX_DAILY_VOL)


def excess_return(opens: pd.DataFrame, spy_opens: pd.Series, horizon: int) -> pd.DataFrame:
    """How much more than SPY each stock made over the same days (bought at T+1's open, sold
    `horizon` days later): the gain from picking it instead of just holding SPY."""
    return forward_return(opens, horizon).sub(forward_return(spy_opens.to_frame("SPY"), horizon)["SPY"], axis=0)


def risk_units(vol60: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """A stock's typical move over `horizon` days. Dividing a gain by it gives a gain per unit of
    risk: a +10% jump of a calm stock counts more than +10% of a wild one."""
    return vol60 * np.sqrt(horizon)


def to_rows(frames: dict[str, pd.DataFrame], mask: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per (date, symbol) where mask is True, one column per feature."""
    keep = mask.fillna(False).astype(bool).stack(future_stack=True)
    keep = keep[keep]
    cols = {k: v.stack(future_stack=True).reindex(keep.index) for k, v in frames.items()}
    return pd.DataFrame(cols, dtype="float32")


def train_rows_before(row_dates: pd.Index, calendar: pd.DatetimeIndex, test_start: pd.Timestamp,
                      horizon: int) -> np.ndarray:
    """True for rows whose label (bought at the next open, sold `horizon` trading days later) was
    fully known before test_start: the sale happened before the first test day."""
    first = calendar.searchsorted(test_start)            # position of the first test day
    cut = first - (horizon + 2)                          # last day whose label ends before it
    if cut < 0:
        return np.zeros(len(row_dates), bool)
    return np.asarray(row_dates <= calendar[cut])


def load_wide(cfg: dict, before: pd.Timestamp | None = None) -> dict:
    """The ~500-stock universe (data/universe/, see universe.py) as dates x symbols tables, plus SPY
    and the may-buy table. `before`: drop every day from that date on (keeps unseen years unseen)."""
    import json
    from data import _split_columns, load_market
    from universe import UNIVERSE_DIR, load_history, may_buy
    pool = json.loads((UNIVERSE_DIR / "pool.json").read_text(encoding="utf-8"))
    frames = load_history(pool)
    if before is not None:
        frames = {s: f[f.index < before] for s, f in frames.items()}
    cal = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
    cal = cal[cal >= pd.Timestamp(cfg["start_date"])]
    parts = {s: _split_columns(f) for s, f in frames.items()}
    table = lambda key: pd.DataFrame({s: p[key] for s, p in parts.items()}).reindex(cal)   # noqa: E731
    m = load_market(["SPY"], [], cfg["start_date"])
    spy, spy_opens = m.closes["SPY"], m.opens["SPY"]
    if before is not None:
        spy, spy_opens = spy[spy.index < before], spy_opens[spy_opens.index < before]
    return {"opens": table("opens"), "closes": table("closes"), "raw_closes": table("raw_closes"),
            "volumes": pd.DataFrame({s: f["Volume"] for s, f in frames.items()}).reindex(cal).astype(float),
            "eligible": may_buy(frames, cal), "spy": spy, "spy_opens": spy_opens, "calendar": cal}


def make_model():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(**MODEL_SETTINGS)


def fit(X: pd.DataFrame, y: pd.Series, clip: float = LABEL_CLIP):
    """Train on rows X with labels y, capped at +-clip so a few huge outliers can't dominate."""
    model = make_model()
    model.fit(X[FEATURES].to_numpy(), y.clip(-clip, clip).to_numpy())
    return model


def predict(model, X: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(X[FEATURES].to_numpy()), index=X.index)


def calibrate(pred: pd.Series, actual: pd.Series, top: int = 5, clip: float = 0.30) -> tuple[float, float]:
    """How big the model's favorite picks' gains really were, compared with what it predicted.

    Fits actual = a + b x predicted on each day's `top` predictions (the ones the bot would buy),
    on days the model hadn't seen. Picking the best of ~500 noisy predictions makes the winner look
    better than it is ("winner's curse"), so b is usually well under 1. b is kept between 0 and 1:
    predictions are only ever shrunk, never stretched or flipped. b = 0 means no skill was seen:
    every calibrated prediction is then the same, and the bot just holds SPY unless that's huge.
    Realized gains are capped at +-clip so one +185% trade can't decide the fit."""
    df = pd.DataFrame({"p": pred, "y": actual}).dropna()
    if df.empty:
        return 0.0, 0.0
    df = df[df.groupby(level=0)["p"].rank(ascending=False, method="first") <= top]
    y = df["y"].clip(-clip, clip)
    b = float(np.polyfit(df["p"], y, 1)[0]) if len(df) >= 30 and df["p"].std() > 0 else 0.0
    b = min(max(b, 0.0), 1.0)
    return float(y.mean() - b * df["p"].mean()), b


def round_trip_hurdle(costs: Costs, position_dollars: float) -> float:
    """What a buy + sell costs, as a share of the position: two fees plus slippage both ways.
    $45 with Binance's fee: 2 x $0.17 / $45 + 2 x 0.10% = 0.96%."""
    if position_dollars <= 0:
        return float("inf")
    return 2 * costs.stock_fee(position_dollars) / position_dollars + 2 * costs.stock_slippage_pct / 100


class PickerStrategy:
    """Trades the model's predictions (dates x symbols of predicted `horizon`-day returns).

    Buys the stocks with the highest predicted gain, but only above the round-trip cost plus
    `margin`, into at most `slots` positions of invested/slots each. Holds each for `horizon`
    trading days; then keeps it if the model still expects a gain (keeping costs no fee),
    otherwise sells. Days without predictions: no new buys.
    """

    def __init__(self, preds: pd.DataFrame, horizon: int, slots: int, costs: Costs, account_dollars: float,
                 invested: float = 0.90, margin: float = 0.0, eligible: pd.DataFrame | None = None):
        self.preds, self.horizon, self.slots, self.invested = preds, horizon, slots, invested
        self.eligible, self.costs, self.account_dollars, self.margin = eligible, costs, account_dollars, margin
        self.size = invested / slots
        self.hurdle = round_trip_hurdle(costs, self.size * account_dollars) + margin
        self.entry: dict[str, int] = {}                  # symbol -> position (in preds.index) when bought
        self._pos = {d: i for i, d in enumerate(preds.index)}

    def warmup(self) -> int:
        return 1

    def target_weights(self, closes_hist: pd.DataFrame, llm_scores=None, held: dict | None = None) -> pd.Series:
        held = {s: w for s, w in (held or {}).items() if w > 0}
        weights = pd.Series(0.0, index=closes_hist.columns)
        date = closes_hist.index[-1]
        now = self._pos.get(date)
        self.entry = {s: i for s, i in self.entry.items() if s in held}     # a buy that didn't fill is forgotten
        p = self.preds.loc[date] if now is not None else pd.Series(dtype=float)
        keep = {}
        for s, w in held.items():
            start = self.entry.setdefault(s, now if now is not None else 0)
            if now is None or now - start < self.horizon:
                keep[s] = w
            elif p.get(s, -1.0) > 0:                     # time's up, but still expected to rise: keep
                keep[s] = w
                self.entry[s] = now
        for s, w in keep.items():
            if s in weights.index:
                weights[s] = w
        free = self.slots - len(keep)
        room = self.invested - sum(keep.values())
        if now is None or free <= 0 or room <= self.size * 0.5:
            return weights
        ok = p.dropna()
        if self.eligible is not None and date in self.eligible.index:
            allowed = self.eligible.loc[date]
            ok = ok[allowed.reindex(ok.index).fillna(False).astype(bool)]
        ok = ok[(ok > self.hurdle) & ~ok.index.isin(list(held)) & ok.index.isin(weights.index)]
        for s in ok.sort_values(ascending=False).index[:free]:
            weights[s] = min(self.size, room)
            room -= weights[s]
            self.entry[s] = now
        return weights


class SpyParkedPicker(PickerStrategy):
    """Like PickerStrategy, but money that isn't in a pick sits in SPY (the S&P 500) instead of cash.

    `preds` must be predicted gains OVER SPY: a pick is worth it only if it beats just holding
    SPY by more than the cost of leaving SPY and coming back (4 orders: sell SPY, buy the stock,
    sell it, buy SPY again; about 1.9% on $45) plus `margin`. SPY is bought or sold only when the
    picks change, so it doesn't pay fees for small drifts.
    """

    def __init__(self, *args, park: str = "SPY", **kwargs):
        super().__init__(*args, **kwargs)
        self.park = park
        self.hurdle = 2 * round_trip_hurdle(self.costs, self.size * self.account_dollars) + self.margin

    def target_weights(self, closes_hist: pd.DataFrame, llm_scores=None, held: dict | None = None) -> pd.Series:
        held = {s: w for s, w in (held or {}).items() if w > 0}
        park_now = held.pop(self.park, 0.0)
        weights = super().target_weights(closes_hist, llm_scores, held)
        picks_before, picks_after = set(held), {s for s, v in weights.items() if v > 0}
        if self.park in weights.index:
            if picks_after != picks_before or (park_now == 0 and not picks_after):
                weights[self.park] = max(self.invested - weights.sum(), 0.0)
            else:
                weights[self.park] = park_now                  # picks unchanged: leave SPY alone
        return weights
