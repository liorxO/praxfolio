from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import pandas as pd

from praxfolio.indicators import rsi
from praxfolio.indicators import sma as compute_sma
from praxfolio.models import BarSeries

from .base import Signals, Strategy

if TYPE_CHECKING:
    from praxfolio.backtest.reentry_policy import ReentryPolicy
    from praxfolio.backtest.trailing_stop import TrailingStop


@dataclass
class ComposerHolyGrailStrategy(Strategy):
    """Best-effort reconstruction of the publicly described "Holy Grail"
    strategy from composer.trade -- a daily rotation across 6 leveraged/
    inverse ETFs, gated entirely off ONE reference symbol's (TQQQ) own
    trend/RSI regime, not each traded symbol's own price action. This is
    fundamentally different from every other Strategy here (which decides
    each symbol independently from that symbol's own bars, per the base
    class's docstring) -- see prepare_universe/Strategy.prepare_universe
    for how the cross-symbol dependency is threaded through.

    Regime, applied every bar (source page's own wording, reconstructed --
    not the literal Composer rule tree, which isn't public):
      1. TQQQ > SMA(trend_window) [uptrend]:
           RSI(rsi_period) > rsi_overheat_threshold -> hold overheat_symbol
           else -> hold uptrend_symbol (TQQQ itself)
      2. TQQQ <= SMA(trend_window) [downtrend]:
           RSI < rsi_oversold_primary_threshold -> hold bounce_primary_symbol
           elif RSI < rsi_oversold_secondary_threshold -> hold bounce_secondary_symbol
           elif TQQQ < SMA(hedge_window) -> hold whichever of
               hedge_symbol_a/hedge_symbol_b had the stronger trailing
               relative_strength_window-bar return
           else -> hold uptrend_symbol (fallback: downtrend but neither
               oversold nor below the shorter SMA either)

    Two things flagged rather than silently "fixed": (1)
    rsi_oversold_secondary_threshold's default (30) is a STRICTLY TIGHTER
    condition than rsi_oversold_primary_threshold's default (31), so as
    literally described that branch never fires (any bar meeting RSI<30
    already matched RSI<31 above it) -- kept verbatim since it mirrors the
    source page's own description, not a guess at the real Composer
    symphony's actual (non-public) tree. (2) The source page doesn't give
    an exact relative-strength rule for the SQQQ/BSV hedge choice --
    relative_strength_window's default (10) is this reconstruction's own
    assumption, not sourced from the page."""

    # Not CLI-exposed (yet) -- changing any of these away from their
    # defaults also requires updating fixed_universe below to match, since
    # the CLI needs the tradable symbol list BEFORE a strategy instance
    # (and thus these fields) exists, to know what to fetch in the first
    # place. Direct Python construction with custom tickers is possible but
    # would need its own explicit `symbols=` passed to `BacktestEngine.run`
    # rather than relying on fixed_universe's CLI fallback.
    regime_symbol: str = "TQQQ"
    uptrend_symbol: str = "TQQQ"
    overheat_symbol: str = "UVXY"
    bounce_primary_symbol: str = "TECL"
    bounce_secondary_symbol: str = "SOXL"
    hedge_symbol_a: str = "SQQQ"
    hedge_symbol_b: str = "BSV"

    fixed_universe: ClassVar[list[str]] = ["TQQQ", "UVXY", "TECL", "SOXL", "SQQQ", "BSV"]

    trend_window: int = 200
    hedge_window: int = 20
    rsi_period: int = 10
    rsi_overheat_threshold: float = 79.0
    rsi_oversold_primary_threshold: float = 31.0
    rsi_oversold_secondary_threshold: float = 30.0
    relative_strength_window: int = 10

    cash_buffer_percent: float = 20.0
    # Target fraction of equity left in cash rather than deployed into
    # whichever ETF the regime currently selects (see position_size_fraction
    # below) -- "often keeps ~20% cash" per the source page, not an exact
    # published number either.

    entry_stop_loss_percent: float | None = None
    trailing_stop: TrailingStop | None = None
    reentry_policy: ReentryPolicy | None = None

    def __post_init__(self) -> None:
        if self.trend_window < 1 or self.hedge_window < 1 or self.rsi_period < 1:
            raise ValueError("trend_window, hedge_window, and rsi_period must all be >= 1")
        if self.relative_strength_window < 1:
            raise ValueError("relative_strength_window must be >= 1")
        if not 0 <= self.cash_buffer_percent < 100:
            raise ValueError("cash_buffer_percent must be in [0, 100)")
        if self.entry_stop_loss_percent is not None and self.entry_stop_loss_percent <= 0:
            raise ValueError("entry_stop_loss_percent must be > 0 (it's a magnitude, not a signed offset)")

    @property
    def warmup_bars(self) -> int:
        return max(self.trend_window, self.hedge_window, self.rsi_period, self.relative_strength_window)

    def prepare_universe(self, universe: dict[str, BarSeries]) -> None:
        tqqq = universe[self.regime_symbol].closes
        sma_long = compute_sma(tqqq, self.trend_window)
        sma_short = compute_sma(tqqq, self.hedge_window)
        rsi_line = rsi(tqqq, self.rsi_period)

        # Reindexed onto TQQQ's own calendar defensively -- these are the
        # same US-listed ETFs on the same NYSE trading calendar as TQQQ, so
        # this should already align exactly; ffill only guards a stray gap.
        mom_a = universe[self.hedge_symbol_a].closes.pct_change(self.relative_strength_window)
        mom_b = universe[self.hedge_symbol_b].closes.pct_change(self.relative_strength_window)
        mom_a = mom_a.reindex(tqqq.index).ffill()
        mom_b = mom_b.reindex(tqqq.index).ffill()
        hedge_pick = pd.Series(
            [self.hedge_symbol_a if a >= b else self.hedge_symbol_b for a, b in zip(mom_a, mom_b)],
            index=tqqq.index,
        )

        uptrend = tqqq > sma_long
        downtrend = ~uptrend
        overheated = rsi_line > self.rsi_overheat_threshold
        oversold_primary = rsi_line < self.rsi_oversold_primary_threshold
        oversold_secondary = rsi_line < self.rsi_oversold_secondary_threshold
        below_hedge_sma = tqqq < sma_short

        selection = pd.Series(self.uptrend_symbol, index=tqqq.index)
        selection = selection.mask(uptrend & overheated, self.overheat_symbol)
        selection = selection.mask(downtrend & oversold_primary, self.bounce_primary_symbol)
        selection = selection.mask(
            downtrend & ~oversold_primary & oversold_secondary, self.bounce_secondary_symbol
        )
        hedge_cond = downtrend & ~oversold_primary & ~oversold_secondary & below_hedge_sma
        selection = selection.mask(hedge_cond, hedge_pick)

        self._selection = selection
        # Stashed for generate_signals -- all three are computed from (and
        # only meaningful against) TQQQ's own price, so they're only ever
        # attached to TQQQ's own panel below, never any of the other 5
        # rotation symbols' (each on its own unrelated $ price scale).
        self._sma_long = sma_long
        self._sma_short = sma_short
        self._rsi = rsi_line

    def generate_signals(self, bars: BarSeries) -> Signals:
        symbol = bars.symbol
        selection = self._selection.reindex(bars.df.index).ffill()
        is_selected = selection == symbol
        was_selected = is_selected.shift(1, fill_value=False)
        buy_trigger = is_selected & ~was_selected
        sell_trigger = ~is_selected & was_selected

        buy_reason = pd.Series(index=bars.df.index, dtype=object)
        for t in buy_trigger[buy_trigger].index:
            buy_reason.loc[t] = f"Holy Grail regime rotates into {symbol}"

        sell_reason = pd.Series(index=bars.df.index, dtype=object)
        for t in sell_trigger[sell_trigger].index:
            sell_reason.loc[t] = f"Holy Grail regime rotates out of {symbol} into {selection.loc[t]}"

        # SMA(200)/SMA(20) only make sense overlaid on TQQQ's own $ price
        # scale (they ARE TQQQ's price, smoothed) -- shown only on its own
        # panel. RSI, on the other hand, drives the rotation decision for
        # EVERY one of the 6 symbols equally (it's the shared regime signal,
        # not TQQQ-panel-specific) and lives on its own [0, 100] axis
        # regardless of which symbol's panel it's drawn under -- so it's
        # shown on all 6, not just TQQQ's.
        indicators: dict[str, pd.Series] = {}
        if symbol == self.regime_symbol:
            indicators = {
                f"SMA({self.trend_window})": self._sma_long.reindex(bars.df.index),
                f"SMA({self.hedge_window})": self._sma_short.reindex(bars.df.index),
            }
        secondary_indicators = {f"RSI({self.rsi_period})": self._rsi.reindex(bars.df.index)}

        return Signals(
            buy_trigger, sell_trigger, buy_reason, sell_reason,
            indicators=indicators, secondary_indicators=secondary_indicators,
        )

    def secondary_indicator_reference_lines(self, symbol: str) -> dict[str, list[tuple[float, str]]]:
        return {
            f"RSI({self.rsi_period})": [
                (self.rsi_overheat_threshold, f"{self.rsi_overheat_threshold:g}"),
                (self.rsi_oversold_primary_threshold, f"{self.rsi_oversold_primary_threshold:g}"),
                # rsi_oversold_secondary_threshold (SOXL's own 30 default) is
                # deliberately NOT drawn here -- it's a strictly tighter
                # condition than rsi_oversold_primary_threshold's 31 default
                # (see this class's own docstring), so it never actually
                # fires; a near-overlapping second "oversold" line one unit
                # away would read as two distinct meaningful thresholds when
                # only one is actually reachable.
            ],
        }

    def position_size_fraction(self, n: int) -> float:
        # Ignores n -- at most one of the 6 rotation symbols is ever
        # selected at a time (generate_signals's buy/sell edges are mutually
        # exclusive across symbols by construction), so the usual 1/n
        # equal-weight split would put only 1/6 of equity to work despite
        # never holding more than one position. Fixed fraction instead,
        # regardless of how many symbols are in the universe.
        return 1 - self.cash_buffer_percent / 100
