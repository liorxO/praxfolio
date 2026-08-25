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
    # entry_price/exit_price/shares below all stay on Yahoo's split-adjusted
    # scale, needed for continuity in every $/% calculation on this class
    # (pnl, return_percent, r_multiple, MFE/MAE...) -- see
    # BarSeries.raw_closes' own docstring for why that scale alone can look
    # nonsensical (a billions-of-dollars entry_price, a fraction-of-a-share
    # count) for a heavily reverse-split symbol like UVXY. raw_entry_price/
    # raw_exit_price are the as-traded, real-dollar equivalents -- purely
    # for DISPLAY (chart Y-positions, trades table, tooltips); nothing here
    # recomputes pnl/return_percent/etc. from them.
    raw_entry_price: float
    shares: float
    entry_commission: float
    entry_explanation: str
    equity_at_entry: float
    position_size_percent: float  # (shares * entry_price) / equity_at_entry * 100
    initial_risk_percent: float | None  # distance from entry to stop-loss, if one was configured -- the "R" unit

    exit_date: pd.Timestamp | None = None
    exit_price: float | None = None
    raw_exit_price: float | None = None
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
    volatility_percent: float | None = None
    # Standard deviation of the underlying's own bar-over-bar % returns
    # across every bar this trade was open (entry bar through exit bar
    # inclusive) -- NOT annualized, unlike Metrics.volatility: a trade's own
    # holding period is usually far too short for an annualized figure
    # (derived from just a handful of bars) to mean anything, so this is
    # reported at the bar's own native cadence instead -- "how much this
    # trade typically swung per bar while held." Complements MFE/MAE: those
    # two mark the single best/worst POINT reached, this measures how choppy
    # the whole ride was in between. None (not NaN, matching every other
    # optional field on this class) if the trade didn't span enough bars for
    # a standard deviation to be defined (fewer than 2 return observations,
    # i.e. entry and exit on the same or adjacent bars).

    milestone_events: list[tuple[pd.Timestamp, int, float, float]] = field(default_factory=list)
    # (date, milestone_number, stop_level, raw_stop_level) recorded each time
    # a milestone-based trailing stop's milestone count increased while this
    # trade was open (see TrailingStop.current_milestone) -- stop_level (the
    # adjusted-scale one) is also read by ReentryPolicy for actual reentry
    # decisions (see LastExit.milestone_events), so it must stay untouched;
    # raw_stop_level is purely for chart annotation ("i" markers showing
    # where the ratchet advanced), not consumed by any calculation. Empty
    # for trades without a milestone-based trailing stop.

    @property
    def is_open(self) -> bool:
        return self.exit_date is None

    @property
    def raw_shares(self) -> float:
        """The real, as-traded share count as of entry -- see
        raw_entry_price's own note for why `shares` alone, on the adjusted
        scale, can read as a nonsensical fraction for a heavily
        reverse-split symbol. Derived rather than stored: shares*entry_price
        and raw_shares*raw_entry_price are the same real dollar amount by
        construction (see walk.py's entries loop), so this recovers cleanly
        from the three already-recorded fields without walk.py needing to
        track it separately."""
        return self.shares * self.entry_price / self.raw_entry_price
