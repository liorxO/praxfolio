from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd


@dataclass
class Trade:
    """One symbol's full round trip (or still-open entry) in a backtest.

    Modeled after standard trade-journal/backtest-record fields (entry/exit
    context, MAE/MFE, R-multiple, position sizing, holding period), not just
    the bare entry/exit prices -- useful once trades are compared across
    strategies or exported for analysis.

    entry_explanation/exit_explanation are human-readable strings (from
    Signals.buy_reason/sell_reason, or built in-line for a stop-loss/
    trailing-stop exit) shown on hover for the corresponding marker in
    EquityChart.
    """

    trade_id: int
    symbol: str
    strategy_name: str
    direction: Literal["long"]  # long-only for now; kept explicit so a future
    # short-selling strategy is additive, not a breaking rename of this field.

    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    entry_commission: float
    entry_explanation: str
    equity_at_entry: float
    position_size_percent: float  # (shares * entry_price) / equity_at_entry * 100
    initial_risk_percent: float | None  # distance from entry to stop-loss, if one was configured -- the "R" unit

    exit_date: pd.Timestamp | None = None
    exit_price: float | None = None
    exit_commission: float | None = None
    exit_reason: Literal["signal", "stop_loss", "trailing_stop"] | None = None
    exit_explanation: str | None = None
    equity_at_exit: float | None = None

    pnl: float | None = None
    return_percent: float | None = None
    r_multiple: float | None = None  # pnl / initial risk in dollars; None if no stop-loss was configured
    holding_period_days: int | None = None
    holding_period_bars: int | None = None
    max_favorable_excursion_percent: float | None = None  # best unrealized gain % while open
    max_adverse_excursion_percent: float | None = None  # worst unrealized loss % while open (<= 0)

    step_events: list[tuple[pd.Timestamp, int, float]] = field(default_factory=list)
    # (date, step_number, stop_level) recorded each time a stepped trailing
    # stop's milestone count increased while this trade was open (see
    # TrailingStop.current_step) -- purely for chart annotation ("i" markers
    # showing where the ratchet advanced), not consumed by any calculation.
    # Empty for trades without a stepped trailing stop.

    @property
    def is_open(self) -> bool:
        return self.exit_date is None
