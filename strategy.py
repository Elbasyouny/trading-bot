"""The strategy: decides WHAT the portfolio should hold. It never places orders itself.

Baseline rule (classic trend-following + momentum, not tuned to any data):
  Hold a symbol only if
    - price is above its 200-day moving average (long-term uptrend), and
    - the 50-day average is above the 200-day average, and
    - it has gone up over the last ~6 months (126 trading days).
  Size each holding by inverse volatility: calmer assets get more money,
  wild ones (like crypto) get less, so each position carries similar risk.

Phase 2 hook: `llm_scores` lets the Llama news model vote. Each score is in
[-1, +1] (-1 = very bearish, +1 = very bullish). With llm_weight = 0 it is ignored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class TrendMomentumStrategy:
    def __init__(self, fast_ma: int = 50, slow_ma: int = 200, momentum_lookback: int = 126,
                 vol_lookback: int = 60, llm_weight: float = 0.0, buy_threshold: float = 0.5):
        self.fast_ma = fast_ma
        self.slow_ma = slow_ma
        self.momentum_lookback = momentum_lookback
        self.vol_lookback = vol_lookback
        self.llm_weight = llm_weight
        self.buy_threshold = buy_threshold

    def warmup(self) -> int:
        """Days of history needed before the first decision."""
        return max(self.slow_ma, self.momentum_lookback + 1, self.vol_lookback + 1)

    def technical_scores(self, closes_hist: pd.DataFrame) -> pd.Series:
        """1.0 = trend and momentum say hold, 0.0 = stay out. Uses only data up to today."""
        window = closes_hist.iloc[-self.warmup():]
        has_history = window.notna().all() & (len(closes_hist) >= self.warmup())
        last = closes_hist.iloc[-1]
        fast = closes_hist.iloc[-self.fast_ma:].mean()
        slow = closes_hist.iloc[-self.slow_ma:].mean()
        momentum = last / closes_hist.iloc[-self.momentum_lookback - 1] - 1
        ok = has_history & (last > slow) & (fast > slow) & (momentum > 0)
        return ok.astype(float)

    def target_weights(self, closes_hist: pd.DataFrame,
                       llm_scores: pd.Series | None = None, held: dict | None = None) -> pd.Series:
        """Fraction of total equity to hold in each symbol (before the risk guard trims it).
        `held` (what the account owns now) isn't needed here: this strategy only looks at prices."""
        tech = self.technical_scores(closes_hist)
        score = tech
        use_llm = llm_scores is not None and self.llm_weight > 0
        if use_llm:
            llm = llm_scores.reindex(tech.index).fillna(0.0).clip(-1, 1)
            score = (1 - self.llm_weight) * tech + self.llm_weight * llm
            score = score.where(tech > 0, 0.0)  # the AI can veto or resize a buy, never force one alone

        weights = pd.Series(0.0, index=closes_hist.columns)
        chosen = score[score >= self.buy_threshold].index
        if len(chosen) == 0:
            return weights

        rets = closes_hist[chosen].pct_change(fill_method=None).iloc[-self.vol_lookback:]
        vol = rets.std().replace(0, np.nan)
        inv_vol = (1 / vol).dropna()
        if inv_vol.empty:
            return weights
        if use_llm:
            # Tilt sizes toward the names Llama likes: +1 score -> up to (1 + llm_weight) x size.
            inv_vol = inv_vol * (1 + self.llm_weight * llm[inv_vol.index])
        weights[inv_vol.index] = inv_vol / inv_vol.sum()
        return weights


def rsi(closes: pd.DataFrame, days: int) -> pd.Series:
    """RSI (relative strength index) on the last row, 0-100: how strong the recent up days were
    compared with the down days (Wilder's smoothing). Under 10 with days=2: it just fell hard."""
    change = closes.diff()
    up = change.clip(lower=0).ewm(alpha=1 / days, adjust=False).mean().iloc[-1]
    down = (-change.clip(upper=0)).ewm(alpha=1 / days, adjust=False).mean().iloc[-1]
    out = 100 - 100 / (1 + up / down.replace(0, np.nan))
    return out.where(down > 0, 100.0).where(up + down > 0, 50.0)


class DipBuyStrategy:
    """DAILY strategy: buy the dip in an uptrend, sell on the bounce (short-term mean reversion).

    Textbook rules (Larry Connors' 2-day RSI strategy, published 2008), not tuned to any data:
      Buy  a symbol whose price is above its 200-day moving average (long-term uptrend)
           and whose 2-day RSI is under 10 (it just fell sharply for a day or two).
      Sell it once its close is back above its 5-day moving average (it bounced).
    Up to `slots` positions of equal size (90% of the account split between them, so price
    rises don't break the 5%-cash rule right away). When more symbols qualify than there are
    free slots, the most oversold (lowest RSI) go first. A held position keeps its size until
    it bounces: no topping up losers, no trimming winners.

    `eligible` (optional, dates x symbols of True/False) says which symbols may be bought each
    day, e.g. only stocks over $1 that trade enough. Held positions are always allowed to exit.
    """

    def __init__(self, trend_ma: int = 200, exit_ma: int = 5, rsi_days: int = 2, rsi_buy: float = 10.0,
                 slots: int = 5, invested: float = 0.90, eligible: pd.DataFrame | None = None,
                 llm_weight: float = 0.0, buy_threshold: float = 0.5):
        self.trend_ma, self.exit_ma, self.rsi_days, self.rsi_buy = trend_ma, exit_ma, rsi_days, rsi_buy
        self.slots, self.invested, self.eligible = slots, invested, eligible
        self.llm_weight, self.buy_threshold = llm_weight, buy_threshold

    def warmup(self) -> int:
        return max(self.trend_ma, 60) + 1

    def target_weights(self, closes_hist: pd.DataFrame, llm_scores: pd.Series | None = None,
                       held: dict | None = None) -> pd.Series:
        """`held`: symbol -> fraction of the account it is worth now."""
        held = {s: w for s, w in (held or {}).items() if w > 0}
        weights = pd.Series(0.0, index=closes_hist.columns)
        if len(closes_hist) < self.warmup():
            return weights
        recent = closes_hist.iloc[-self.warmup():]
        last = recent.iloc[-1]
        trend = recent.iloc[-self.trend_ma:].mean()
        exit_avg = recent.iloc[-self.exit_ma:].mean()

        # Keep what hasn't bounced yet (a missing price today is not a reason to sell).
        keep = {s: w for s, w in held.items() if s in weights.index and not bool(last.get(s) > exit_avg.get(s))}
        for s, w in keep.items():
            weights[s] = w

        free = self.slots - len(keep)
        room = self.invested - sum(keep.values())
        if free <= 0 or room <= 0:
            return weights
        strength = rsi(recent.iloc[-60:], self.rsi_days)
        full_history = recent.iloc[-self.trend_ma:].notna().all()
        buy = full_history & last.notna() & (last > trend) & (strength < self.rsi_buy)
        if self.eligible is not None:
            row = (self.eligible.loc[:recent.index[-1]].iloc[-1] if len(self.eligible.loc[:recent.index[-1]])
                   else pd.Series(False, index=weights.index))
            buy &= row.reindex(weights.index).fillna(False).astype(bool)
        if llm_scores is not None and self.llm_weight > 0:   # Llama can veto a buy, never force one
            llm = llm_scores.reindex(weights.index).fillna(0.0).clip(-1, 1)
            buy &= (1 - self.llm_weight) + self.llm_weight * llm >= self.buy_threshold
        candidates = strength[buy & ~weights.index.isin(list(held))].sort_values()
        chosen = list(candidates.index[:free])
        if chosen:
            size = min(self.invested / self.slots, room / len(chosen))
            weights[chosen] = size
        return weights

    def reason(self, closes_hist: pd.DataFrame, symbol: str, buying: bool) -> str:
        """Why it buys or sells `symbol` on the last day of closes_hist, in words."""
        recent = closes_hist[symbol].iloc[-self.warmup():]
        last = recent.iloc[-1]
        if buying:
            strength = float(rsi(recent.iloc[-60:].to_frame(), self.rsi_days).iloc[0])
            trend = recent.iloc[-self.trend_ma:].mean()
            return (f"2-day RSI {strength:.1f} (under {self.rsi_buy:g}: a sharp dip); "
                    f"{last / trend - 1:+.0%} vs its {self.trend_ma}-day average (uptrend)")
        avg = recent.iloc[-self.exit_ma:].mean()
        if last > avg:
            return f"closed {last / avg - 1:+.1%} above its {self.exit_ma}-day average: it bounced, take the profit"
        return "the risk guard sells it (a limit was crossed)"
