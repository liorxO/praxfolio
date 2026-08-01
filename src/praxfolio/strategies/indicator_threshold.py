from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from praxfolio.models import BarSeries

from .base import Signals, Strategy
from .conditions import IndicatorRequirement

if TYPE_CHECKING:
    from praxfolio.backtest.reentry_policy import ReentryPolicy
    from praxfolio.backtest.trailing_stop import TrailingStop

_COMBINE_MODES = {"all", "any"}


def _combine_triggers(triggers: list[pd.Series], combine: str, bars: BarSeries) -> pd.Series:
    if not triggers:
        return pd.Series(False, index=bars.df.index)
    result = triggers[0]
    for t in triggers[1:]:
        result = (result & t) if combine == "all" else (result | t)
    return result


@dataclass
class IndicatorThresholdStrategy(Strategy):
    """Long-only: buy when ALL (buy_combine="all") or ANY (="any") of
    buy_conditions' IndicatorRequirements are met, sell the same way against
    sell_conditions -- generic across indicator+rule combinations, so a new
    idea like "RSI(10) crosses above 60 AND price above its own SMA(200)" is
    a config file, not a new Strategy subclass. sell_conditions may be empty
    (no organic sell signal at all -- exits only via entry_stop_loss_percent/
    trailing_stop, same as BuyAndHoldStrategy never selling by signal
    either)."""

    buy_conditions: list[dict] = field(default_factory=list)
    buy_combine: str = "all"
    sell_conditions: list[dict] = field(default_factory=list)
    sell_combine: str = "all"
    entry_stop_loss_percent: float | None = None
    trailing_stop: TrailingStop | None = None
    reentry_policy: ReentryPolicy | None = None

    def __post_init__(self) -> None:
        if not self.buy_conditions:
            raise ValueError("buy_conditions must have at least one indicator requirement")
        if self.buy_combine not in _COMBINE_MODES:
            raise ValueError(f"buy_combine must be one of {sorted(_COMBINE_MODES)}")
        if self.sell_combine not in _COMBINE_MODES:
            raise ValueError(f"sell_combine must be one of {sorted(_COMBINE_MODES)}")
        if self.entry_stop_loss_percent is not None and self.entry_stop_loss_percent <= 0:
            raise ValueError("entry_stop_loss_percent must be > 0 (it's a magnitude, not a signed offset)")
        # Conditions arrive as plain dicts from YAML/TOML params (or already-
        # built IndicatorRequirement objects, if constructed directly from
        # Python) -- IndicatorRequirement(**c) is a no-op validation pass
        # either way, since a dict unpacks straight into the dataclass's own
        # fields. Public (not _-prefixed): equity.py's header-pill summary
        # reads these directly, the same way it already reads a plain field
        # like SMAThresholdStrategy.window -- these ARE the resolved config,
        # just parsed into IndicatorRequirement objects instead of raw dicts.
        self.buy_requirements = [
            c if isinstance(c, IndicatorRequirement) else IndicatorRequirement(**c) for c in self.buy_conditions
        ]
        self.sell_requirements = [
            c if isinstance(c, IndicatorRequirement) else IndicatorRequirement(**c) for c in self.sell_conditions
        ]

    @property
    def warmup_bars(self) -> int:
        # indicator_period alone isn't enough once a condition's confirm_bars
        # > 1 -- a confirm-run/confirm-hold/slope check over the last N bars
        # needs N bars of already-valid indicator history behind it too, or
        # the first few bars of the requested display range would evaluate
        # against a still-warming-up run/streak. Same "slightly generous
        # rather than exact minimum" approach SMAThresholdStrategy's own
        # `window + (positive_slope_window or 0)` already takes.
        periods = [
            r.indicator_period + r.confirm_bars_needed
            for r in self.buy_requirements + self.sell_requirements
        ]
        return max(periods) if periods else 0

    def secondary_indicator_reference_lines(self, symbol: str) -> dict[str, list[tuple[float, str]]]:
        # Every reference line comes straight from a configured condition's
        # own threshold value -- nothing hardcoded, so it always matches
        # whatever buy_conditions/sell_conditions actually say, even after
        # editing the config. Two requirements on the same indicator (e.g.
        # RSI buy at 30, sell at 80) draw two separate lines; a repeated
        # value only draws once.
        lines: dict[str, list[tuple[float, str]]] = {}
        for r in self.buy_requirements + self.sell_requirements:
            if not r.is_secondary:
                continue
            entries = lines.setdefault(r.display_name, [])
            for pair in r.reference_lines():
                if pair not in entries:
                    entries.append(pair)
        return lines

    def generate_signals(self, bars: BarSeries) -> Signals:
        buy_trigger = _combine_triggers([r.trigger(bars) for r in self.buy_requirements], self.buy_combine, bars)
        sell_trigger = _combine_triggers([r.trigger(bars) for r in self.sell_requirements], self.sell_combine, bars)
        buy_joiner = " AND " if self.buy_combine == "all" else " OR "
        sell_joiner = " AND " if self.sell_combine == "all" else " OR "

        buy_reason = pd.Series(index=bars.df.index, dtype=object)
        for t in buy_trigger[buy_trigger].index:
            buy_reason.loc[t] = "Buy: " + buy_joiner.join(r.describe(bars, t) for r in self.buy_requirements)

        sell_reason = pd.Series(index=bars.df.index, dtype=object)
        for t in sell_trigger[sell_trigger].index:
            sell_reason.loc[t] = "Sell: " + sell_joiner.join(r.describe(bars, t) for r in self.sell_requirements)

        # Each IndicatorRequirement produces exactly one chart series, keyed
        # by its own display_name -- the same requirement used on both the
        # buy and sell side (e.g. RSI(14) thresholds at both 30 and 80)
        # collapses to one chart line via display_name-keyed dicts, not two
        # overlapping duplicates.
        indicators: dict[str, pd.Series] = {}
        secondary_indicators: dict[str, pd.Series] = {}
        for r in self.buy_requirements + self.sell_requirements:
            target = secondary_indicators if r.is_secondary else indicators
            target.setdefault(r.display_name, r.chart_series(bars))

        return Signals(
            buy_trigger, sell_trigger, buy_reason, sell_reason,
            indicators=indicators, secondary_indicators=secondary_indicators,
        )
