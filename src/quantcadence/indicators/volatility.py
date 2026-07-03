from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class BollingerBands:
    """Rolling mean with upper/lower bands at `num_std` standard deviations."""

    window: int
    num_std: float
    middle: pd.Series
    upper: pd.Series
    lower: pd.Series


def bollinger_bands(prices: pd.Series, window: int, num_std: float = 2.0) -> BollingerBands:
    if window < 1:
        raise ValueError("Bollinger Bands window must be >= 1")
    middle = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    return BollingerBands(
        window=window,
        num_std=num_std,
        middle=middle,
        upper=middle + num_std * std,
        lower=middle - num_std * std,
    )
