from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from quantcadence.models import BarSeries

if TYPE_CHECKING:
    # Only for type hints -- quantcadence.backtest already imports
    # quantcadence.strategies (engine.py), so a real runtime import here
    # would be circular. Safe under this file's own `from __future__ import
    # annotations`, which defers annotation evaluation entirely.
    from quantcadence.backtest.reentry_policy import ReentryPolicy
    from quantcadence.backtest.trailing_stop import TrailingStop


@dataclass
class Signals:
    """Vectorized per-symbol entry/exit triggers, aligned to that symbol's own BarSeries.df.index."""

    buy_trigger: pd.Series   # bool
    sell_trigger: pd.Series  # bool
    buy_reason: pd.Series    # object/str, populated only where buy_trigger is True
    sell_reason: pd.Series   # object/str, populated only where sell_trigger is True
    indicators: dict[str, pd.Series] = field(default_factory=dict)
    # Named indicator lines (e.g. {"SMA(150)": sma_line}) the strategy wants
    # drawn on a price panel for display -- purely cosmetic, not consumed by
    # the engine's walk. Empty for strategies with nothing meaningful to plot
    # (e.g. BuyAndHoldStrategy).


class Strategy(ABC):
    """Generates long-only entry/exit triggers for one symbol at a time.

    Purely vectorized and stateless: no position-state awareness (flat vs
    long). The engine's sequential walk owns that state, including
    evaluating stop_loss_percent/trailing_stop against the remembered entry
    price and re-arming entries per reentry_policy. All three are engine-
    level concerns, available to any Strategy subclass -- walk.py reads them
    generically off `strategy.*`, never gated to one specific strategy
    class.
    """

    stop_loss_percent: float | None = None
    trailing_stop: TrailingStop | None = None
    reentry_policy: ReentryPolicy | None = None

    @property
    def warmup_bars(self) -> int:
        """How many bars of history before the requested display range this
        strategy needs already fetched so its own rolling-window indicators
        (e.g. an SMA) have a real, non-NaN value on day 1 of that range,
        rather than needing `window` days to elapse first. 0 by default (no
        rolling-window indicators) -- a strategy with one overrides this."""
        return 0

    @abstractmethod
    def generate_signals(self, bars: BarSeries) -> Signals:
        """Vectorized buy/sell triggers, with human-readable reasons for each."""
