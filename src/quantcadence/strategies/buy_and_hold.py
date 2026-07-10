from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantcadence.models import BarSeries

from .base import Signals, Strategy


@dataclass
class BuyAndHoldStrategy(Strategy):
    """Benchmark: buy at the first bar, never sell. Used by BacktestEngine
    to compute the equal-weight buy & hold comparison line."""

    def generate_signals(self, bars: BarSeries) -> Signals:
        buy_trigger = pd.Series(False, index=bars.df.index)
        buy_trigger.iloc[0] = True
        buy_reason = pd.Series(index=bars.df.index, dtype=object)
        buy_reason.iloc[0] = "Buy & hold: entered at the start of the backtest window"
        return Signals(
            buy_trigger=buy_trigger,
            sell_trigger=pd.Series(False, index=bars.df.index),
            buy_reason=buy_reason,
            sell_reason=pd.Series(index=bars.df.index, dtype=object),
        )
