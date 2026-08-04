from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from praxfolio.indicators import atr
from praxfolio.models import BarSeries


class TrailingStop(ABC):
    """A path-dependent protective stop that ratchets with a position's
    favorable excursion -- engine-owned like Strategy.entry_stop (not
    strategy-specific), checked in walk.py's exits loop against whichever
    price fill_timing already resolved for that bar."""

    def reference_series(self, bars: BarSeries) -> pd.Series | None:
        """Precomputed once per symbol before the walk loop, aligned to
        bars.df.index. ATR-style stops resolve their level here (a pure
        function of price history, independent of any open position);
        stops based on the position's own peak (tracked as
        _OpenPosition.best_price) have no such precomputable series and
        leave this at the default, None."""
        return None

    @property
    def warmup_bars(self) -> int:
        """How many bars of history before the requested display range this
        rule needs already fetched so reference_series() has a real value on
        day 1 of that range. 0 by default (no rolling window)."""
        return 0

    @abstractmethod
    def stop_price(
        self,
        t: pd.Timestamp,
        entry_price: float,
        best_price_since_entry: float,
        reference: pd.Series | None,
    ) -> float | None:
        """Stop level to compare against this bar's fill price for an open
        long position. `reference` is this symbol's full reference_series()
        (or None) -- implementations that use it look up reference.loc[t]
        themselves. None means "no stop defined yet" (e.g. before an
        ATR-based stop's rolling window has enough bars) -- walk.py treats
        None as "doesn't fire this bar"."""

    def explain(
        self,
        price: float,
        entry_price: float,
        best_price_since_entry: float,
        stop: float,
    ) -> str:
        """Human-readable explanation for why this stop fired, shown on
        hover for the "Sell (trailing stop)" chart marker -- default is a
        bare price/stop comparison; concrete classes override to name
        themselves and include their own percent/configuration so it's
        clear WHICH rule and WHAT threshold caused the exit."""
        return f"Trailing stop: price {price:.2f} <= stop {stop:.2f} (best price since entry {best_price_since_entry:.2f})"

    def current_milestone(
        self,
        t: pd.Timestamp,
        entry_price: float,
        best_price_since_entry: float,
        reference: pd.Series | None,
    ) -> int | None:
        """Current discrete milestone number for stops that ratchet in
        distinct milestones (e.g. MilestoneGainCaptureTrailingStop) -- None
        for continuous/rolling stops with no such concept. Purely for chart
        annotation (a small milestone-reached marker); never affects
        stop_price() itself."""
        return None


@dataclass
class PercentTrailingStop(TrailingStop):
    """stop = best CLOSE price since entry * (1 - percent/100). The gap
    between price and stop stays a constant percent of the peak, scaling up
    1:1 with price."""

    percent: float

    def __post_init__(self) -> None:
        if self.percent <= 0:
            raise ValueError("percent must be > 0 (it's a magnitude, not a signed offset)")

    def stop_price(self, t, entry_price, best_price_since_entry, reference) -> float:
        return best_price_since_entry * (1 - self.percent / 100)

    def explain(self, price, entry_price, best_price_since_entry, stop) -> str:
        return (
            f"Trailing stop (percent {self.percent:.1f}%): price {price:.2f} fell to/below stop {stop:.2f} "
            f"-- {self.percent:.1f}% below peak {best_price_since_entry:.2f}"
        )


@dataclass
class ChandelierTrailingStop(TrailingStop):
    """Classic Chandelier Exit (Chuck LeBeau): stop = rolling highest high
    over `period` bars, minus `multiplier` times the Average True Range over
    the same period. Self-adjusts to the symbol's own volatility -- widens
    in choppy stretches, tightens in calm ones -- instead of one fixed
    percent. Precomputed once per symbol since it's a pure function of price
    history, independent of any specific trade's entry date."""

    period: int = 22
    multiplier: float = 3.0

    def __post_init__(self) -> None:
        if self.period < 1:
            raise ValueError("period must be >= 1")
        if self.multiplier <= 0:
            raise ValueError("multiplier must be > 0")

    def reference_series(self, bars: BarSeries) -> pd.Series:
        highest_high = bars.df["high"].rolling(window=self.period).max()
        atr_line = atr(bars.df["high"], bars.df["low"], bars.df["close"], self.period)
        return highest_high - self.multiplier * atr_line

    @property
    def warmup_bars(self) -> int:
        return self.period

    def stop_price(self, t, entry_price, best_price_since_entry, reference: pd.Series) -> float | None:
        value = reference.loc[t]
        return None if pd.isna(value) else value

    def explain(self, price, entry_price, best_price_since_entry, stop) -> str:
        return (
            f"Trailing stop (Chandelier {self.period}/{self.multiplier:.1f}x ATR): "
            f"price {price:.2f} fell to/below stop {stop:.2f} "
            f"(highest high over {self.period} bars minus {self.multiplier:.1f}x ATR)"
        )


@dataclass
class GainCaptureTrailingStop(TrailingStop):
    """For every `price_rise_percent` the price rises since entry, the stop
    only rises by `stop_rise_percent`, which must be smaller -- so the gap
    between price and stop WIDENS the further a trade runs (more room on a
    big winner), the opposite scaling of PercentTrailingStop. Continuous,
    not stepwise: only the ratio between the two actually drives the math,
    both are exposed separately because that's the more intuitive framing.
    Starts exactly at breakeven (gain%=0 -> stop=entry_price) -- no initial
    cushion below entry, by design (confirmed with the user)."""

    price_rise_percent: float
    stop_rise_percent: float

    def __post_init__(self) -> None:
        if self.price_rise_percent <= 0 or self.stop_rise_percent <= 0:
            raise ValueError("price_rise_percent and stop_rise_percent must both be > 0")
        if self.stop_rise_percent >= self.price_rise_percent:
            raise ValueError("stop_rise_percent must be < price_rise_percent")

    def stop_price(self, t, entry_price, best_price_since_entry, reference) -> float:
        gain_percent = (best_price_since_entry - entry_price) / entry_price * 100
        # gain_percent is in percent units (e.g. 10 for a 10% rise) -- divide
        # by 100 to get back to a fraction before applying it to entry_price,
        # or this wildly overshoots (a mere 10% gain would otherwise inflate
        # the stop by 10 * ratio = 500%, instead of the intended 5%).
        return entry_price * (1 + (gain_percent / 100) * self.stop_rise_percent / self.price_rise_percent)

    def explain(self, price, entry_price, best_price_since_entry, stop) -> str:
        gain_percent = (best_price_since_entry - entry_price) / entry_price * 100
        return (
            f"Trailing stop (gain-capture {self.price_rise_percent:.1f}%/{self.stop_rise_percent:.1f}%): "
            f"price {price:.2f} fell to/below stop {stop:.2f} -- {gain_percent:.1f}% peak gain since entry, "
            f"capturing {self.stop_rise_percent}/{self.price_rise_percent:.0f} of it"
        )


@dataclass
class MilestoneGainCaptureTrailingStop(TrailingStop):
    """A staircase sibling to GainCaptureTrailingStop: flat between
    milestones instead of a smooth ramp. Milestones are cumulative from
    entry -- every complete `milestone_size_percent` of (peak) gain since
    entry reaches one more milestone, at (theoretical) price level
    milestone_price(n) = entry * (1 + n*milestone_size_percent/100).

    The STOP at milestone n sits `stop_above_prev_milestone_percent` above
    the PREVIOUS milestone's own PRICE level -- not the previous milestone's
    stop, and not entry: stop(n) = milestone_price(n-1) *
    (1 + stop_above_prev_milestone_percent/100), where
    milestone_price(0) = entry_price. So milestone 1's stop is
    stop_above_prev_milestone_percent above entry; milestone 2's stop jumps
    to stop_above_prev_milestone_percent above wherever milestone 1 actually
    got crossed (roughly entry*(1+milestone_size_percent/100)) -- a much
    bigger jump than stop_above_prev_milestone_percent alone, since it's
    measured off the (larger) milestone_size_percent spacing, not off the
    previous stop (confirmed with the user via a worked example: this
    replaces an earlier, incorrect version of this class that compounded
    the stop percent off the previous STOP instead of the previous
    milestone's PRICE). The stop stays one milestone behind the running
    price, by design. stop_above_prev_milestone_percent must be smaller
    than milestone_size_percent so the stop stays below price at the
    instant each milestone fires (same reasoning as GainCaptureTrailingStop,
    whose own price_rise_percent/stop_rise_percent are a DIFFERENT pair of
    params for a continuous, not milestone-based, mechanism -- deliberately
    not shared with this class despite the superficial similarity).

    Returns None (no stop yet) until the first milestone is reached --
    deliberately does NOT take its own initial-floor parameter. Pass
    --initial-stop-loss-percent (an alias for the engine's existing,
    independent Strategy.entry_stop) alongside this if you want protection
    before the first milestone; that fixed stop is already checked first,
    every bar, regardless of any trailing stop -- and its own
    early_profit_guard (see entry_stop.py) can raise it above entry even
    before this class's first milestone ever fires, if that floor alone
    isn't reached soon enough."""

    milestone_size_percent: float
    stop_above_prev_milestone_percent: float

    def __post_init__(self) -> None:
        if self.milestone_size_percent <= 0 or self.stop_above_prev_milestone_percent <= 0:
            raise ValueError("milestone_size_percent and stop_above_prev_milestone_percent must both be > 0")
        if self.stop_above_prev_milestone_percent >= self.milestone_size_percent:
            raise ValueError("stop_above_prev_milestone_percent must be < milestone_size_percent")

    def _milestones(self, entry_price: float, best_price_since_entry: float) -> int:
        gain_percent = (best_price_since_entry - entry_price) / entry_price * 100
        return math.floor(gain_percent / self.milestone_size_percent)

    def _previous_milestone_price(self, entry_price: float, milestones: int) -> float:
        return entry_price * (1 + (milestones - 1) * self.milestone_size_percent / 100)

    def stop_price(self, t, entry_price, best_price_since_entry, reference) -> float | None:
        milestones = self._milestones(entry_price, best_price_since_entry)
        if milestones <= 0:
            return None
        return self._previous_milestone_price(entry_price, milestones) * (
            1 + self.stop_above_prev_milestone_percent / 100
        )

    def explain(self, price, entry_price, best_price_since_entry, stop) -> str:
        milestones = self._milestones(entry_price, best_price_since_entry)
        previous_milestone_price = self._previous_milestone_price(entry_price, milestones)
        return (
            f"Trailing stop (milestone-gain {self.milestone_size_percent:.1f}%/"
            f"{self.stop_above_prev_milestone_percent:.1f}%): milestone {milestones} reached "
            f"({milestones * self.milestone_size_percent:.1f}% peak gain), stop locked at "
            f"{self.stop_above_prev_milestone_percent:.1f}% above milestone {milestones - 1}'s price "
            f"({previous_milestone_price:.2f}) = {stop:.2f}; price {price:.2f} fell below it"
        )

    def current_milestone(self, t, entry_price, best_price_since_entry, reference) -> int:
        return max(0, self._milestones(entry_price, best_price_since_entry))


def resolve_trailing_stop(
    mode: str | None,
    percent: float | None,
    atr_period: int,
    atr_multiplier: float,
    gain_price_rise_percent: float | None,
    gain_stop_rise_percent: float | None,
    milestone_size_percent: float | None = None,
    milestone_stop_above_prev_percent: float | None = None,
) -> TrailingStop | None:
    """None (mode omitted) disables trailing stops entirely, mirroring
    resolve_entry_stop's own percent=None convention. gain_price_rise_percent/
    gain_stop_rise_percent are gain-capture-only; milestone_size_percent/
    milestone_stop_above_prev_percent are milestone-gain-only -- despite the
    superficial similarity between the two modes, they're deliberately
    separate params (see MilestoneGainCaptureTrailingStop's own docstring),
    not one shared pair."""
    if mode is None:
        return None
    key = mode.strip().lower()
    if key == "percent":
        if percent is None:
            raise ValueError("--trailing-stop-percent is required when --trailing-stop-mode is 'percent'")
        return PercentTrailingStop(percent=percent)
    if key == "atr":
        return ChandelierTrailingStop(period=atr_period, multiplier=atr_multiplier)
    if key == "gain-capture":
        if gain_price_rise_percent is None or gain_stop_rise_percent is None:
            raise ValueError(
                "--trailing-stop-price-rise-percent and --trailing-stop-stop-rise-percent are both required "
                "when --trailing-stop-mode is 'gain-capture'"
            )
        return GainCaptureTrailingStop(
            price_rise_percent=gain_price_rise_percent, stop_rise_percent=gain_stop_rise_percent
        )
    if key == "milestone-gain":
        if milestone_size_percent is None or milestone_stop_above_prev_percent is None:
            raise ValueError(
                "--trailing-stop-milestone-size-percent and "
                "--trailing-stop-stop-above-prev-milestone-percent are both required when "
                "--trailing-stop-mode is 'milestone-gain'"
            )
        return MilestoneGainCaptureTrailingStop(
            milestone_size_percent=milestone_size_percent,
            stop_above_prev_milestone_percent=milestone_stop_above_prev_percent,
        )
    raise ValueError(
        f"Unknown trailing stop mode '{mode}'. Valid options: percent, atr, gain-capture, milestone-gain"
    )
