from __future__ import annotations

import pandas as pd


def rsi(prices: pd.Series, period: int) -> pd.Series:
    """Relative Strength Index: 100 - 100/(1 + avg_gain/avg_loss), each a
    PLAIN rolling mean over `period` (Cutler's RSI) rather than Wilder's
    exponential smoothing -- matches this codebase's existing ATR
    convention (see average_true_range.py's identical note): no other
    indicator here uses Wilder smoothing, so this doesn't introduce a
    second one-off smoothing convention just for RSI.

    A flat window (avg_loss == 0, i.e. no down days) divides out to +inf,
    correctly giving RSI=100 (maximally overbought) with no special-casing
    needed; a totally flat window (avg_gain == avg_loss == 0) divides out
    to NaN, same as any other indicator's undefined value during warm-up.
    """
    if period < 1:
        raise ValueError("RSI period must be >= 1")
    delta = prices.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    return 100 - 100 / (1 + gain / loss)
