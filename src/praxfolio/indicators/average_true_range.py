from __future__ import annotations

import pandas as pd


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True Range: max(high-low, |high-prev_close|, |low-prev_close|)."""
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    """Average True Range: a plain rolling mean of True Range over `period`
    (matches sma()'s plain-rolling-mean convention, not Wilder's exponential
    smoothing -- no other indicator here uses that, so this doesn't
    introduce a second one-off smoothing convention just for this)."""
    if period < 1:
        raise ValueError("ATR period must be >= 1")
    return true_range(high, low, close).rolling(window=period).mean()
