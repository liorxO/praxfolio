from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantcadence.indicators import sma
from quantcadence.models import BarSeries

from .base import Signals, Strategy


def _confirm_run(cond: pd.Series, confirm_days: int) -> pd.Series:
    """True on exactly the Nth consecutive day `cond` has held (N = confirm_days)."""
    groups = (~cond).cumsum()
    run_length = cond.groupby(groups).cumcount()
    return run_length.where(cond, 0) == confirm_days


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
    slope_threshold_percent: float | None = None
    stop_loss_percent: float | None = None

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be >= 1")
        if self.buy_confirm_days < 1 or self.sell_confirm_days < 1:
            raise ValueError("confirm_days must be >= 1")
        if self.stop_loss_percent is not None and self.stop_loss_percent <= 0:
            raise ValueError("stop_loss_percent must be > 0 (it's a magnitude, not a signed offset)")

    def generate_signals(self, bars: BarSeries) -> Signals:
        close = bars.closes
        sma_line = sma(close, self.window)
        buy_cond = close > sma_line * (1 + self.buy_threshold_percent / 100)
        sell_cond = close < sma_line * (1 - self.sell_threshold_percent / 100)
        buy_trigger = _confirm_run(buy_cond, self.buy_confirm_days)
        sell_trigger = _confirm_run(sell_cond, self.sell_confirm_days)
        sma_slope_percent = sma_line.pct_change() * 100
        if self.slope_threshold_percent is not None:
            buy_trigger = buy_trigger & (sma_slope_percent > self.slope_threshold_percent)

        buy_reason = pd.Series(index=close.index, dtype=object)
        for t in buy_trigger[buy_trigger].index:
            slope_note = (
                f"; SMA slope {sma_slope_percent.loc[t]:+.2f}% > {self.slope_threshold_percent:.2f}%"
                if self.slope_threshold_percent is not None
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
