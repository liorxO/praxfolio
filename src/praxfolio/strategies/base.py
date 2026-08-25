from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import pandas as pd

from praxfolio.models import BarSeries

if TYPE_CHECKING:
    # Only for type hints -- praxfolio.backtest already imports
    # praxfolio.strategies (engine.py), so a real runtime import here
    # would be circular. Safe under this file's own `from __future__ import
    # annotations`, which defers annotation evaluation entirely.
    from praxfolio.backtest.entry_stop import EntryStop
    from praxfolio.backtest.reentry_policy import ReentryPolicy
    from praxfolio.backtest.trailing_stop import TrailingStop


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
    # (e.g. BuyAndHoldStrategy). Shares the price panel's own $ y-axis, so
    # only for lines already in the same units as price (a moving average) --
    # see secondary_indicators below for anything on a different scale.

    secondary_indicators: dict[str, pd.Series] = field(default_factory=dict)
    # Same idea as `indicators`, but for oscillator-type lines that do NOT
    # share price's $ scale (e.g. a 0-100-bounded RSI) -- drawn on their own
    # fixed [0, 100] right-hand axis instead of the price panel's own $
    # y-axis. Empty by default, same as `indicators`.


class Strategy(ABC):
    """Generates long-only entry/exit triggers for one symbol at a time.

    Purely vectorized and stateless: no position-state awareness (flat vs
    long). The engine's sequential walk owns that state, including
    evaluating entry_stop/trailing_stop against the remembered entry price
    and re-arming entries per reentry_policy. All three are engine-level
    concerns, available to any Strategy subclass -- walk.py reads them
    generically off `strategy.*`, never gated to one specific strategy
    class.
    """

    entry_stop: EntryStop | None = None
    trailing_stop: TrailingStop | None = None
    reentry_policy: ReentryPolicy | None = None

    fixed_universe: ClassVar[list[str] | None] = None
    # A strategy whose tradable symbols are an inherent part of the strategy
    # itself (e.g. ComposerHolyGrailStrategy's fixed 6-ETF rotation, where
    # the whole rule set is written in terms of those specific tickers) sets
    # this instead of leaving it to the CLI's usual explicit symbol
    # arguments -- `pf backtest <name> --start ... --end ...` with no
    # symbols at all falls back to this list. None (the default) means "the
    # user must supply symbols," today's only behavior for every other
    # strategy.

    allow_position_topup: ClassVar[bool] = False
    # False (every existing strategy, unchanged): a buy trigger for a symbol
    # that's already held is silently ignored (see walk()'s entries loop) --
    # a strategy is expected to exit and re-enter (rotate) rather than add
    # to an open position. BuyAndHoldStrategy is the one exception (see its
    # own docstring): with periodic contributions configured, it re-fires
    # its buy trigger on each contribution date specifically so that new
    # cash buys MORE shares of the same position instead of sitting idle --
    # walk() blends that into the existing Trade (weighted-average cost
    # basis) rather than opening a second, independent lot.

    @property
    def warmup_bars(self) -> int:
        """How many bars of history before the requested display range this
        strategy needs already fetched so its own rolling-window indicators
        (e.g. an SMA) have a real, non-NaN value on day 1 of that range,
        rather than needing `window` days to elapse first. 0 by default (no
        rolling-window indicators) -- a strategy with one overrides this."""
        return 0

    def prepare_universe(self, universe: dict[str, BarSeries]) -> None:
        """Called once by the engine/walk, before generate_signals() is
        called for any individual symbol -- a hook for strategies whose
        signals for one symbol depend on ANOTHER symbol's own price history
        (e.g. a rotation strategy gating which ETF to hold off a shared
        regime computed from one reference symbol's RSI/moving averages).
        generate_signals() itself only ever receives ONE symbol's own bars
        (see its docstring: "one symbol at a time"), so cross-symbol logic
        has nowhere else to precompute/cache what it needs. No-op by
        default -- a strategy with no such cross-symbol dependency (i.e.
        every strategy so far except ComposerHolyGrailStrategy) never needs
        to override this."""

    def secondary_indicator_reference_lines(self, symbol: str) -> dict[str, list[tuple[float, str]]]:
        """Static horizontal threshold lines to draw across a secondary
        (oscillator) indicator's own subplot row -- e.g. RSI's overbought/
        oversold levels -- keyed by that indicator's own name (must match a
        key in Signals.secondary_indicators for this to show up at all).
        These are fixed strategy CONFIGURATION (the thresholds generate_signals
        itself compares against), not per-bar data, so this is a plain query
        equity.py calls directly on the strategy rather than something
        threaded through Signals/BacktestResult like the indicator lines
        themselves. Empty by default -- a strategy with no secondary
        indicators never needs this either."""
        return {}

    def position_size_fraction(self, n: int) -> float:
        """Fraction of currently-available equity to spend on a single new
        entry. 1/n by default -- equal-weight across up to `n`
        concurrently-held symbols, today's only behavior for every existing
        strategy. A rotation strategy that holds at most ONE symbol at a
        time (see ComposerHolyGrailStrategy) overrides this to ignore `n`
        entirely and return a fixed fraction instead (e.g. 0.8, leaving 20%
        in cash), since dividing by `n` would otherwise only ever put
        1/n of equity to work despite never holding more than one position."""
        return 1.0 / n

    @abstractmethod
    def generate_signals(self, bars: BarSeries) -> Signals:
        """Vectorized buy/sell triggers, with human-readable reasons for each."""
