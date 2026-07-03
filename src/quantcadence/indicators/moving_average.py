from __future__ import annotations

import pandas as pd


def sma(prices: pd.Series, window: int) -> pd.Series:
    """Simple moving average of `prices` over `window` periods."""
    if window < 1:
        raise ValueError("SMA window must be >= 1")
    return prices.rolling(window=window).mean()
