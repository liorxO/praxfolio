from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from praxfolio.indicators import rsi, sma
from praxfolio.models import BarSeries

_INDICATORS = {"rsi", "sma"}
_THRESHOLD_CONDITIONS = {"above", "below"}
_CROSS_CONDITIONS = {"cross_above", "cross_below"}
# "positive_slope"/"negative_slope" -- non-strict: flat (equal) bars still
# count, only an actual reversal breaks the streak. Named to match
# SMAThresholdStrategy's own positive_slope_window, not "rising"/"falling",
# which would wrongly suggest every single step must strictly increase.
_SLOPE_CONDITIONS = {"positive_slope", "negative_slope"}
_CONDITIONS = _THRESHOLD_CONDITIONS | _CROSS_CONDITIONS | _SLOPE_CONDITIONS
_CONDITION_LABELS = {
    "cross_above": "cross above",
    "cross_below": "cross below",
    "above": "above",
    "below": "below",
    "positive_slope": "positive slope",
    "negative_slope": "negative slope",
}
# Indicators whose own `value` is a percent (of price, or of the indicator's
# own scale) -- drives whether descriptions append a "%" sign. rsi's value
# is a plain 0-100 level, not a percent, so it's excluded.
_PERCENT_INDICATORS = {"sma"}


def _confirm_run(cond: pd.Series, confirm_bars: int) -> pd.Series:
    """True on exactly the Nth consecutive bar `cond` has held (N = confirm_bars)
    -- a PULSE, firing once per run then going false again even while `cond`
    keeps holding. Bar-count, not calendar-time -- however many bars
    confirm_bars actually spans depends entirely on the backtest's own
    --resolution/resolution: setting (1d, 1h, 15m, ...), same as every other
    rolling-window calculation in this codebase (an SMA(200) is 200 BARS
    too, not 200 days). Shared with SMAThresholdStrategy (imported from
    there), which has its own identical need for this."""
    groups = (~cond).cumsum()
    run_length = cond.groupby(groups).cumcount()
    return run_length.where(cond, 0) == confirm_bars


def _confirm_hold(cond: pd.Series, confirm_bars: int) -> pd.Series:
    """True from the Nth consecutive bar `cond` has held ONWARD, for as long
    as it keeps holding -- a SUSTAINED gate, not a one-bar pulse. Mirrors
    what a plain rolling(N).sum() == N "all of the last N bars were true"
    check computes, just via run-length instead of a sliding window. Needed
    whenever a confirm-bars condition is meant to stay eligible until an
    INDEPENDENTLY-timed second condition (e.g. a slope gate) also lines up,
    rather than pulsing on one exact bar that might never coincide with the
    other condition's own bar. Shared with SMAThresholdStrategy (imported
    from there), which has its own identical need for this."""
    groups = (~cond).cumsum()
    run_length = cond.groupby(groups).cumcount()
    return (run_length >= confirm_bars) & cond


@dataclass
class Condition:
    """One require-entry -- a single true/false check (a threshold, a
    crossing, or a slope direction) against whichever indicator its parent
    IndicatorRequirement names. Never used standalone -- always one entry
    in an IndicatorRequirement's own `require` list, which supplies the
    actual data series this checks against (see IndicatorRequirement.trigger)."""

    condition: str
    # Unit depends on the parent IndicatorRequirement's own `indicator`, not
    # on this Condition -- for "sma" it's a PERCENT distance from the SMA
    # (0.8 means 0.8%, matching _PERCENT_INDICATORS below and the "%" the
    # rendered report always appends for it); for "rsi" it's a plain 0-100
    # level (60 means the RSI value 60, no "%"). Required for every
    # condition except the two slope ones (see __post_init__).
    value: float | None = None
    confirm_bars: int = 1
    # Only meaningful for "above"/"below": forces the SUSTAINED (_confirm_hold)
    # reading instead of the default PULSE (_confirm_run) one -- e.g. to keep
    # a threshold condition eligible for as long as it holds, so ANDing it
    # with an independently-timed slope condition (always sustained itself,
    # see _SLOPE_CONDITIONS below) doesn't miss a bar where both are true
    # just because they didn't first become true on the exact same bar.
    # False (unchanged default behavior) unless set -- only matters once
    # this condition is combined with another one in the same `require` list.
    sustained: bool = False

    def __post_init__(self) -> None:
        if self.condition not in _CONDITIONS:
            raise ValueError(f"Unknown condition '{self.condition}'. Valid: {', '.join(sorted(_CONDITIONS))}")
        if self.confirm_bars < 1:
            raise ValueError("confirm_bars must be >= 1")
        if self.confirm_bars > 1 and self.condition in _CROSS_CONDITIONS:
            raise ValueError("confirm_bars > 1 doesn't apply to cross_above/cross_below (already one bar)")
        if self.condition in _SLOPE_CONDITIONS:
            if self.value is not None:
                raise ValueError(f"value isn't used by '{self.condition}' (a slope check, not a threshold) -- omit it")
        elif self.value is None:
            raise ValueError(f"value is required for condition '{self.condition}'")

    def trigger(self, compare_line: pd.Series, chart_line: pd.Series) -> pd.Series:
        """compare_line is what threshold/crossing checks compare against
        (IndicatorRequirement._compare_series); chart_line is the raw
        indicator line slope checks run against (IndicatorRequirement.
        chart_series) -- for sma these are two DIFFERENT quantities (percent
        distance from price vs. the SMA's own $ value), so both are passed
        in rather than derived here."""
        if self.condition in _SLOPE_CONDITIONS:
            step = chart_line.diff()
            step_ok = step >= 0 if self.condition == "positive_slope" else step <= 0
            return _confirm_hold(step_ok, self.confirm_bars)
        level_ok = compare_line > self.value if self.condition in ("cross_above", "above") else compare_line < self.value
        if self.condition in _THRESHOLD_CONDITIONS:
            if self.sustained:
                return _confirm_hold(level_ok, self.confirm_bars)
            if self.confirm_bars == 1:
                return level_ok
            return _confirm_run(level_ok, self.confirm_bars)
        # cross_above/cross_below: edge only, the single bar the level
        # condition first holds -- matches every other Strategy in this
        # codebase's pulse-style triggers (see SMAThresholdStrategy,
        # ComposerHolyGrailStrategy), not a level that stays True for as
        # long as the condition holds.
        return level_ok & ~level_ok.shift(1, fill_value=False)

    def _bars_suffix(self) -> str:
        return f" for {self.confirm_bars} bars in a row" if self.confirm_bars > 1 else ""

    def describe(self, compare_line: pd.Series, chart_line: pd.Series, t: pd.Timestamp, value_unit: str) -> str:
        label = _CONDITION_LABELS[self.condition]
        if self.condition in _SLOPE_CONDITIONS:
            return f"{label}{self._bars_suffix()} (={chart_line.loc[t]:.2f})"
        return f"{label} {self.value:g}{value_unit}{self._bars_suffix()} (={compare_line.loc[t]:.2f})"

    def describe_config(self, value_unit: str) -> str:
        """Same wording as describe(), minus the per-bar computed value --
        for a static, bar-independent summary (e.g. the header pill), not
        tied to any one point in the backtest."""
        label = _CONDITION_LABELS[self.condition]
        if self.condition in _SLOPE_CONDITIONS:
            return f"{label}{self._bars_suffix()}"
        return f"{label} {self.value:g}{value_unit}{self._bars_suffix()}"


@dataclass
class IndicatorRequirement:
    """One indicator instance (e.g. SMA(200)) plus every Condition that must
    ALL hold against it -- the actual unit IndicatorThresholdStrategy's
    buy_conditions/sell_conditions lists are made of, built directly from a
    plain dict in a YAML/TOML strategy config, so a new indicator+rule
    combination is config, not a new Strategy subclass.

    require's own conditions are always ANDed together (there's no
    realistic case for "SMA above 0.8% OR SMA has a positive slope" on the
    SAME indicator instance) -- OR belongs between DIFFERENT indicators,
    via IndicatorThresholdStrategy's own buy_combine/sell_combine="any"."""

    indicator: str
    indicator_period: int = 14
    require: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.indicator not in _INDICATORS:
            raise ValueError(f"Unknown indicator '{self.indicator}'. Valid: {', '.join(sorted(_INDICATORS))}")
        if self.indicator_period < 1:
            raise ValueError("indicator_period must be >= 1")
        if not self.require:
            raise ValueError("require must have at least one condition")
        # Conditions arrive as plain dicts from YAML/TOML params (or already-
        # built Condition objects, if constructed directly from Python) --
        # Condition(**c) is a no-op validation pass either way, since a dict
        # unpacks straight into the dataclass's own fields.
        self.conditions = [c if isinstance(c, Condition) else Condition(**c) for c in self.require]

    def _compare_series(self, bars: BarSeries) -> pd.Series:
        """The series threshold/crossing conditions actually compare
        against -- RSI's own 0-100 line, or price's percent distance from
        its own SMA."""
        if self.indicator == "rsi":
            return rsi(bars.closes, self.indicator_period)
        sma_line = sma(bars.closes, self.indicator_period)
        return (bars.closes - sma_line) / sma_line * 100

    def chart_series(self, bars: BarSeries) -> pd.Series:
        """What gets drawn on the chart -- same as _compare_series for rsi
        (it IS the 0-100 oscillator), but the raw SMA line ($) rather than
        the percent-distance number for sma, since the actual moving average
        overlaid on price is far more legible than a squiggly percent-
        distance line would be. Also what a slope condition's own trend
        check runs against (see Condition.trigger()) -- the raw line's own
        direction, e.g. whether the SMA itself is trending up, NOT the
        direction of the %-distance-from-price value _compare_series uses,
        which is a different quantity entirely."""
        if self.indicator == "rsi":
            return self._compare_series(bars)
        return sma(bars.closes, self.indicator_period)

    @property
    def is_secondary(self) -> bool:
        """True for oscillator-type indicators (fixed 0-100 scale, own
        subplot row), False for indicators sharing price's own $ scale."""
        return self.indicator == "rsi"

    @property
    def display_name(self) -> str:
        return f"{self.indicator.upper()}({self.indicator_period})"

    @property
    def _value_unit(self) -> str:
        return "%" if self.indicator in _PERCENT_INDICATORS else ""

    @property
    def confirm_bars_needed(self) -> int:
        """The largest confirm_bars any of this indicator's own conditions
        needs -- see IndicatorThresholdStrategy.warmup_bars."""
        return max(c.confirm_bars for c in self.conditions)

    def trigger(self, bars: BarSeries) -> pd.Series:
        compare_line = self._compare_series(bars)
        chart_line = self.chart_series(bars)
        result = None
        for c in self.conditions:
            t = c.trigger(compare_line, chart_line)
            result = t if result is None else (result & t)
        return result

    def describe(self, bars: BarSeries, t: pd.Timestamp) -> str:
        compare_line = self._compare_series(bars)
        chart_line = self.chart_series(bars)
        parts = [c.describe(compare_line, chart_line, t, self._value_unit) for c in self.conditions]
        return f"{self.display_name}: " + " AND ".join(parts)

    def describe_config(self) -> str:
        parts = [c.describe_config(self._value_unit) for c in self.conditions]
        return f"{self.display_name}: " + " AND ".join(parts)

    def reference_lines(self) -> list[tuple[float, str]]:
        """Threshold levels worth drawing as horizontal reference lines on
        this indicator's own chart row -- one per above/below/cross_*
        condition (a slope condition has no fixed level to draw, its value
        is always None). A repeated level only draws once."""
        lines: list[tuple[float, str]] = []
        for c in self.conditions:
            if c.condition in _SLOPE_CONDITIONS:
                continue
            pair = (c.value, f"{c.value:g}")
            if pair not in lines:
                lines.append(pair)
        return lines
