from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import pandas as pd

from praxfolio.models import BarSeries

from ..backtest.contribution import contribution_dates
from .base import Signals, Strategy


@dataclass
class BuyAndHoldStrategy(Strategy):
    """Benchmark: buy at the first bar, never sell. Used by BacktestEngine
    to compute the equal-weight buy & hold comparison line.

    contribution_frequency (None by default): when BacktestEngine is
    configured with periodic contributions, it passes the SAME frequency
    here so this benchmark re-fires its own buy trigger on each
    contribution date too -- otherwise a "DCA into SPY" comparison would
    just accumulate contributed cash forever without ever buying more
    shares with it, making the comparison meaningless. See
    contribution_dates() for the exact date rule (shared with walk()'s own
    injection, so the two schedules can never drift apart)."""

    contribution_frequency: str | None = None
    allow_position_topup: ClassVar[bool] = True

    def generate_signals(self, bars: BarSeries) -> Signals:
        buy_trigger = pd.Series(False, index=bars.df.index)
        buy_trigger.iloc[0] = True
        buy_reason = pd.Series(index=bars.df.index, dtype=object)
        buy_reason.iloc[0] = "Buy & hold: entered at the start of the backtest window"
        if self.contribution_frequency is not None:
            for date in contribution_dates(bars.df.index, self.contribution_frequency):
                buy_trigger.loc[date] = True
                buy_reason.loc[date] = f"Buy & hold: reinvesting a {self.contribution_frequency} contribution"
        return Signals(
            buy_trigger=buy_trigger,
            sell_trigger=pd.Series(False, index=bars.df.index),
            buy_reason=buy_reason,
            sell_reason=pd.Series(index=bars.df.index, dtype=object),
        )
