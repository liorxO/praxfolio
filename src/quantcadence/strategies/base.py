from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd

from quantcadence.models import BarSeries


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
    evaluating stop_loss_percent against the remembered entry price.
    """

    stop_loss_percent: float | None = None

    @abstractmethod
    def generate_signals(self, bars: BarSeries) -> Signals:
        """Vectorized buy/sell triggers, with human-readable reasons for each."""
