from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from quantcadence.indicators import sma
from quantcadence.models import BarSeries

from .base import Signals, Strategy

if TYPE_CHECKING:
    from quantcadence.backtest.reentry_policy import ReentryPolicy
    from quantcadence.backtest.trailing_stop import TrailingStop


def _confirm_run(cond: pd.Series, confirm_days: int) -> pd.Series:
    """True on exactly the Nth consecutive day `cond` has held (N = confirm_days)."""
    groups = (~cond).cumsum()
    run_length = cond.groupby(groups).cumcount()
    return run_length.where(cond, 0) == confirm_days


def _confirm_hold(cond: pd.Series, confirm_days: int) -> pd.Series:
    """Like _confirm_run, but stays True for the rest of the run once
    confirmed instead of pulsing for a single day -- needed to combine with
    another gate (like the positive-slope filter) that's evaluated fresh
    every day: with the single-day pulse, a buy is only possible if that
    OTHER gate also happens to be true on that exact one day, so a rally
    that clears the confirm threshold before the slope gate catches up
    permanently misses its only chance to buy for the rest of that run."""
    groups = (~cond).cumsum()
    run_length = cond.groupby(groups).cumcount()
    return (run_length >= confirm_days) & cond


@dataclass
class SMAThresholdStrategy(Strategy):
    """Long-only: buy when price has stayed a threshold percent above a
    single SMA for buy_confirm_days consecutive days, sell on the mirrored
    condition below the SMA, with an optional hard stop-loss from the
    entry price."""

    window: int
    buy_confirm_days: int
    sell_confirm_days: int
    buy_threshold_percent: float
    sell_threshold_percent: float
    # Gates entries only (never exits): requires the SMA to have been
    # non-decreasing (slope >= 0, flat allowed) on every single one of the
    # last `positive_slope_window` bar-over-bar steps, e.g.
    # positive_slope_window=3 means day(t-2)->day(t-1) >= 0,
    # day(t-1)->day(t) >= 0, AND day(t)->day(t+1) >= 0 (3 consecutive
    # non-decreasing steps) -- a strict direction check, not a magnitude/
    # percent threshold, and one DOWN day (slope < 0) anywhere in the window
    # resets it. None disables the gate entirely.
    positive_slope_window: int | None = None
    stop_loss_percent: float | None = None
    trailing_stop: TrailingStop | None = None
    reentry_policy: ReentryPolicy | None = None

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be >= 1")
        if self.buy_confirm_days < 1 or self.sell_confirm_days < 1:
            raise ValueError("confirm_days must be >= 1")
        if self.positive_slope_window is not None and self.positive_slope_window < 1:
            raise ValueError("positive_slope_window must be >= 1")
        if self.stop_loss_percent is not None and self.stop_loss_percent <= 0:
            raise ValueError("stop_loss_percent must be > 0 (it's a magnitude, not a signed offset)")
        # trailing_stop/reentry_policy validate their own params in their
        # own __post_init__ at construction time, before being passed in
        # here -- nothing further to check.

    @property
    def warmup_bars(self) -> int:
        # sma_line needs `window` bars before it's non-NaN; the slope gate
        # (a rolling check on top of the SMA's own diff) needs
        # positive_slope_window more beyond that. Slightly generous rather
        # than the exact minimum -- harmless, just fetches a bit more history.
        return self.window + (self.positive_slope_window or 0)

    def generate_signals(self, bars: BarSeries) -> Signals:
        close = bars.closes
        sma_line = sma(close, self.window)
        buy_cond = close > sma_line * (1 + self.buy_threshold_percent / 100)
        sell_cond = close < sma_line * (1 - self.sell_threshold_percent / 100)
        sell_trigger = _confirm_run(sell_cond, self.sell_confirm_days)
        if self.positive_slope_window is not None:
            # _confirm_hold, not _confirm_run: the slope gate is re-evaluated
            # fresh every day, so the buy needs to stay eligible for as long
            # as the confirm threshold remains met, not just the single day
            # it was first reached -- otherwise a rally that clears the
            # confirm threshold before the SMA's slope catches up permanently
            # misses its only chance to buy (see _confirm_hold's docstring).
            sma_non_decreasing = sma_line.diff() >= 0
            slope_ok = sma_non_decreasing.rolling(self.positive_slope_window).sum() == self.positive_slope_window
            buy_trigger = _confirm_hold(buy_cond, self.buy_confirm_days) & slope_ok
        else:
            buy_trigger = _confirm_run(buy_cond, self.buy_confirm_days)

        buy_reason = pd.Series(index=close.index, dtype=object)
        for t in buy_trigger[buy_trigger].index:
            slope_note = (
                f"; SMA non-decreasing {self.positive_slope_window}/{self.positive_slope_window} days"
                if self.positive_slope_window
                else ""
            )
            buy_reason.loc[t] = (
                f"Buy: {self.buy_confirm_days} consecutive closes ≥{self.buy_threshold_percent:.1f}% "
                f"above SMA({self.window})={sma_line.loc[t]:.2f} (close={close.loc[t]:.2f}){slope_note}"
            )

        sell_reason = pd.Series(index=close.index, dtype=object)
        for t in sell_trigger[sell_trigger].index:
            sell_reason.loc[t] = (
                f"Sell: {self.sell_confirm_days} consecutive closes ≥{self.sell_threshold_percent:.1f}% "
                f"below SMA({self.window})={sma_line.loc[t]:.2f} (close={close.loc[t]:.2f})"
            )

        indicators = {f"SMA({self.window})": sma_line}
        return Signals(buy_trigger, sell_trigger, buy_reason, sell_reason, indicators=indicators)
