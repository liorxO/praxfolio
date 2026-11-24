"""Remember an SMA overheating exit until a fresh below-then-above reset."""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from praxfolio.indicators import sma


@dataclass(frozen=True)
class SMAHibernation:
    enabled: bool = False
    symbol: str = 'QQQ'
    window: int = 200
    threshold_percent: float = 40.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError('hibernation.enabled must be true or false')
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError('hibernation.symbol is required')
        if isinstance(self.window, bool) or not isinstance(self.window, int) or self.window < 1:
            raise ValueError('hibernation.window must be a positive integer')
        if not math.isfinite(self.threshold_percent) or self.threshold_percent <= 0:
            raise ValueError('hibernation.threshold_percent must be finite and greater than zero')

    def cash_mask(self, closes: pd.Series) -> pd.Series:
        """True means cash on this close, with no future prices consulted.

        A close above the upper band enters/restarts hibernation. Merely
        falling back inside the band never releases it. A strictly lower
        close than SMA arms the reset; a later strictly higher close exits.
        Equality does neither. Another overheating close takes precedence
        over re-entry and requires a new below/above cycle.
        """
        if not self.enabled:
            return pd.Series(False, index=closes.index)
        average = sma(closes, self.window)
        asleep = False
        saw_below = False
        mask = []
        for close, mean in zip(closes, average):
            if pd.notna(close) and pd.notna(mean) and mean > 0:
                if close > mean * (1 + self.threshold_percent / 100):
                    asleep = True
                    saw_below = False
                elif asleep:
                    if close < mean:
                        saw_below = True
                    elif saw_below and close > mean:
                        asleep = False
                        saw_below = False
            mask.append(asleep)
        return pd.Series(mask, index=closes.index, dtype=bool)
