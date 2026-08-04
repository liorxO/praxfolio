from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from praxfolio.models import BarSeries

from .base import Signals, Strategy
from .conditions import AndGroup, IndicatorRequirement, OrGroup

if TYPE_CHECKING:
    from praxfolio.backtest.entry_stop import EntryStop
    from praxfolio.backtest.reentry_policy import ReentryPolicy
    from praxfolio.backtest.trailing_stop import TrailingStop

_COMBINE_MODES = {"all", "any"}

_Requirement = IndicatorRequirement | OrGroup | AndGroup


def _combine_triggers(triggers: list[pd.Series], combine: str, bars: BarSeries) -> pd.Series:
    if not triggers:
        return pd.Series(False, index=bars.df.index)
    result = triggers[0]
    for t in triggers[1:]:
        result = (result & t) if combine == "all" else (result | t)
    return result


def _build_requirement(c: dict | _Requirement) -> _Requirement:
    if isinstance(c, (IndicatorRequirement, OrGroup, AndGroup)):
        return c
    if "or" in c:
        return OrGroup(requirements=[_build_requirement(r) for r in c["or"]])
    if "and" in c:
        return AndGroup(requirements=[_build_requirement(r) for r in c["and"]])
    return IndicatorRequirement(**c)


def _flatten(
    requirements: list[_Requirement], predicate: Callable[[IndicatorRequirement], bool]
) -> list[IndicatorRequirement]:
    """Recursively expands any OrGroup/AndGroup entries (arbitrarily nested,
    since either can contain the other -- see _build_requirement) down to
    their leaf IndicatorRequirements -- for the callers below that need to
    walk every individual indicator (warmup sizing, chart reference lines,
    chart series), not the trigger/describe-level list where a group counts
    as one item. `predicate` picks which leaves make it through -- warmup
    sizing cares about `enabled` (a disabled indicator needs no warmup),
    while the two chart-building callers care about `show_on_chart` instead
    (an indicator can be shown on the chart independent of whether it's
    enabled, and vice versa -- see IndicatorRequirement.show_on_chart)."""
    result: list[IndicatorRequirement] = []
    for r in requirements:
        if isinstance(r, (OrGroup, AndGroup)):
            result.extend(_flatten(r.requirements, predicate))
        elif predicate(r):
            result.append(r)
    return result


@dataclass
class IndicatorThresholdStrategy(Strategy):
    """Long-only: buy when ALL (buy_combine="all") or ANY (="any") of
    buy_conditions' IndicatorRequirements are met, sell the same way against
    sell_conditions -- generic across indicator+rule combinations, so a new
    idea like "RSI(10) crosses above 60 AND price above its own SMA(200)" is
    a config file, not a new Strategy subclass. sell_conditions may be empty
    (no organic sell signal at all -- exits only via entry_stop/
    trailing_stop, same as BuyAndHoldStrategy never selling by signal
    either).

    A list entry can also be an {"or": [<requirement>, ...]} group (see
    OrGroup) or an {"and": [<requirement>, ...]} group (see AndGroup)
    instead of a plain indicator requirement, so e.g. sell_combine can stay
    "all" for most of sell_conditions while two specific indicators are
    OR'd together as just one of its items -- and either kind of group can
    nest another group as one of its own children (e.g. an AndGroup inside
    an OrGroup), for cases like "(SMA above 0.5%) OR (RSI cross-above 30
    AND SMA above 0.5%)"."""

    buy_conditions: list[dict] = field(default_factory=list)
    buy_combine: str = "all"
    sell_conditions: list[dict] = field(default_factory=list)
    sell_combine: str = "all"
    entry_stop: EntryStop | None = None
    trailing_stop: TrailingStop | None = None
    reentry_policy: ReentryPolicy | None = None

    def __post_init__(self) -> None:
        if not self.buy_conditions:
            raise ValueError("buy_conditions must have at least one indicator requirement")
        if self.buy_combine not in _COMBINE_MODES:
            raise ValueError(f"buy_combine must be one of {sorted(_COMBINE_MODES)}")
        if self.sell_combine not in _COMBINE_MODES:
            raise ValueError(f"sell_combine must be one of {sorted(_COMBINE_MODES)}")
        # Conditions arrive as plain dicts from YAML/TOML params (or already-
        # built IndicatorRequirement/OrGroup objects, if constructed directly
        # from Python) -- a plain {"indicator": ..., "require": [...]} dict
        # becomes an IndicatorRequirement, a {"or": [...]} dict becomes an
        # OrGroup of them, and either way _build_requirement's dataclass
        # construction is a no-op validation pass. Public (not _-prefixed):
        # equity.py's header-pill summary reads these directly, the same way
        # it already reads a plain field like SMAThresholdStrategy.window --
        # these ARE the resolved config, just parsed into
        # IndicatorRequirement/OrGroup objects instead of raw dicts.
        self.buy_requirements = [_build_requirement(c) for c in self.buy_conditions]
        self.sell_requirements = [_build_requirement(c) for c in self.sell_conditions]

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
            for r in _flatten(self.buy_requirements + self.sell_requirements, lambda c: c.enabled)
        ]
        return max(periods) if periods else 0

    def secondary_indicator_reference_lines(self, symbol: str) -> dict[str, list[tuple[float, str]]]:
        # Every reference line comes straight from a configured condition's
        # own threshold value -- nothing hardcoded, so it always matches
        # whatever buy_conditions/sell_conditions actually say, even after
        # editing the config. Two requirements on the same indicator (e.g.
        # RSI buy at 30, sell at 80) draw two separate lines; a repeated
        # value only draws once. Filtered by show_on_chart, not enabled --
        # a disabled indicator's threshold lines still draw by default (see
        # IndicatorRequirement.show_on_chart).
        lines: dict[str, list[tuple[float, str]]] = {}
        for r in _flatten(self.buy_requirements + self.sell_requirements, lambda c: c.show_on_chart):
            if not r.is_secondary:
                continue
            entries = lines.setdefault(r.display_name, [])
            for pair in r.reference_lines():
                if pair not in entries:
                    entries.append(pair)
        return lines

    def generate_signals(self, bars: BarSeries) -> Signals:
        # A disabled requirement (or an OrGroup/AndGroup with every child
        # inactive) is dropped entirely here, not evaluated-and-ignored --
        # so it can never affect buy_combine/sell_combine's AND/OR (an
        # included-but-always-False trigger would silently kill an "all"
        # combine, and an included-but-always-True one would silently win
        # an "any" combine).
        active_buy = [r for r in self.buy_requirements if r.is_active]
        active_sell = [r for r in self.sell_requirements if r.is_active]
        buy_trigger = _combine_triggers([r.trigger(bars) for r in active_buy], self.buy_combine, bars)
        sell_trigger = _combine_triggers([r.trigger(bars) for r in active_sell], self.sell_combine, bars)
        buy_joiner = " AND " if self.buy_combine == "all" else " OR "
        sell_joiner = " AND " if self.sell_combine == "all" else " OR "

        buy_reason = pd.Series(index=bars.df.index, dtype=object)
        for t in buy_trigger[buy_trigger].index:
            buy_reason.loc[t] = "Buy: " + buy_joiner.join(r.describe(bars, t) for r in active_buy)

        sell_reason = pd.Series(index=bars.df.index, dtype=object)
        for t in sell_trigger[sell_trigger].index:
            sell_reason.loc[t] = "Sell: " + sell_joiner.join(r.describe(bars, t) for r in active_sell)

        # Each IndicatorRequirement produces exactly one chart series, keyed
        # by its own display_name -- the same requirement used on both the
        # buy and sell side (e.g. RSI(14) thresholds at both 30 and 80)
        # collapses to one chart line via display_name-keyed dicts, not two
        # overlapping duplicates. Filtered by show_on_chart, not enabled --
        # see IndicatorRequirement.show_on_chart for why those are separate.
        indicators: dict[str, pd.Series] = {}
        secondary_indicators: dict[str, pd.Series] = {}
        for r in _flatten(self.buy_requirements + self.sell_requirements, lambda c: c.show_on_chart):
            target = secondary_indicators if r.is_secondary else indicators
            target.setdefault(r.display_name, r.chart_series(bars))

        return Signals(
            buy_trigger, sell_trigger, buy_reason, sell_reason,
            indicators=indicators, secondary_indicators=secondary_indicators,
        )
