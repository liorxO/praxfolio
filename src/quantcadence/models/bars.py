from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .resolution import Resolution

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass
class BarSeries:
    """OHLCV bars for one symbol at one resolution.

    The universal market-data container: charts render it today, and
    strategies/the backtest engine will consume it in later steps.

    ``df`` must have a ``DatetimeIndex`` and the columns
    ``open, high, low, close, volume``.
    """

    symbol: str
    resolution: Resolution
    df: pd.DataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.df.index, pd.DatetimeIndex):
            raise ValueError("BarSeries.df must be indexed by a DatetimeIndex")
        missing = [c for c in REQUIRED_COLUMNS if c not in self.df.columns]
        if missing:
            raise ValueError(f"BarSeries.df is missing columns: {missing}")
        if self.df.empty:
            raise ValueError(f"BarSeries for {self.symbol} contains no bars")

    def __len__(self) -> int:
        return len(self.df)

    @property
    def start(self) -> pd.Timestamp:
        return self.df.index[0]

    @property
    def end(self) -> pd.Timestamp:
        return self.df.index[-1]

    @property
    def closes(self) -> pd.Series:
        return self.df["close"]

    @property
    def volumes(self) -> pd.Series:
        return self.df["volume"]
