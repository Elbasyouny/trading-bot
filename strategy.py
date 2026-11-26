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
                       llm_scores: pd.Series | None = None) -> pd.Series:
        """Fraction of total equity to hold in each symbol (before the risk guard trims it)."""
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
