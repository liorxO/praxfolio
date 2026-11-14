from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from praxfolio.indicators import drawdown_from_peak, rsi, sma
from praxfolio.models import BarSeries

_INDICATORS = {"rsi", "sma", "drawdown"}
_THRESHOLD_CONDITIONS = {"above", "below"}
_CROSS_CONDITIONS = {"cross-above", "cross-below"}
# "positive-slope"/"negative-slope" -- non-strict: flat (equal) bars still
# count, only an actual reversal breaks the streak. Named to match
# SMAThresholdStrategy's own positive_slope_window (a separate, unrelated
# parameter -- that one's a Python field name, snake_case like every other
# field in this codebase; condition VALUES like this one are dash-separated
# instead, matching every other user-facing enum-style string value, e.g.
# --trailing-stop-mode milestone-gain), not "rising"/"falling", which would
# wrongly suggest every single step must strictly increase.
_SLOPE_CONDITIONS = {"positive-slope", "negative-slope"}
_CONDITIONS = _THRESHOLD_CONDITIONS | _CROSS_CONDITIONS | _SLOPE_CONDITIONS
_CONDITION_LABELS = {
    "cross-above": "cross above",
    "cross-below": "cross below",
    "above": "above",
    "below": "below",
    "positive-slope": "positive slope",
    "negative-slope": "negative slope",
}
# Indicators whose own `value` is a percent (of price, or of the indicator's
# own scale) -- drives whether descriptions append a "%" sign. rsi's value
# is a plain 0-100 level, not a percent, so it's excluded.
_PERCENT_INDICATORS = {"sma", "drawdown"}


def _run_length(cond: pd.Series) -> pd.Series:
    """1-indexed count of consecutive True bars in the run `cond` is
    currently in (0 wherever cond is False) -- bar 1 of a run is the bar
    cond first becomes True, whether that's a real crossing (the previous
    bar was False) or the very first bar of the whole series (no previous
    bar exists at all). cumsum (not cumcount) is what makes the leading-run
    case correct: cumcount is 0-indexed from each group's first row, but a
    group that starts with a real False "seed" row (the bar just before a
    crossing) gets one extra row for free that a group with no such seed
    (a run already True on bar 1 of the series) doesn't -- cumcount alone
    would silently make that leading run's Nth bar look like its (N-1)th,
    needing one MORE bar than every other run to confirm. cumsum of `cond`
    itself sidesteps that entirely: each group's own True bars are just
    counted 1, 2, 3, ... regardless of whether a seed row precedes them."""
    groups = (~cond).cumsum()
    return cond.groupby(groups).cumsum()


def _confirm_run(cond: pd.Series, confirm_bars: int) -> pd.Series:
    """True on exactly the Nth consecutive bar `cond` has held (N = confirm_bars)
    -- a PULSE, firing once per run then going false again even while `cond`
    keeps holding. Bar-count, not calendar-time -- however many bars
    confirm_bars actually spans depends entirely on the backtest's own
    --resolution/resolution: setting (1d, 1h, 15m, ...), same as every other
    rolling-window calculation in this codebase (an SMA(200) is 200 BARS
    too, not 200 days). Shared with SMAThresholdStrategy (imported from
    there), which has its own identical need for this."""
    return _run_length(cond).where(cond, 0) == confirm_bars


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
    return (_run_length(cond) >= confirm_bars) & cond


def _confirm_cross(level_ok: pd.Series, confirm_bars: int, prior_confirm_bars: int = 0) -> pd.Series:
    """True on exactly the Nth consecutive bar since a GENUINE, OBSERVED
    crossing (level_ok actually transitioning False->True somewhere in this
    series) -- unlike _confirm_run, a run that's already True on bar 1 of
    the whole series NEVER fires, no matter how long it then holds, because
    there's no earlier bar in the data to confirm a real crossing ever
    happened (confirmed with the user: being above from day 1 with no
    observed crossing must not be treated as equivalent to a fresh
    breakout). (~level_ok).cumsum() assigns every row before the first-ever
    False bar to group 0 -- that group only exists at all when level_ok
    started True with no real predecessor, so excluding group 0 excludes
    exactly (and only) that one ambiguous leading run; every other run in
    the series sits in a later group, which by construction is preceded by
    a real False bar (a genuine crossing), and behaves exactly like
    _confirm_run. This is what cross-above/cross-below use instead of a
    bare single-bar edge check, which is just this function's confirm_bars=1
    case.

    prior_confirm_bars (0 = off, the default) adds a second, backward-
    looking requirement: the run of bars immediately BEFORE this crossing
    (where level_ok was False, i.e. on the opposite side of the same
    `value`) must itself have lasted at least that many bars -- e.g. RSI
    below 30 for >= 3 bars, THEN crossing above 30. Each `groups` value
    conveniently already spans exactly one such False-run's LAST bar plus
    the True-run that follows it (every False bar gets its own group
    number, but a True bar keeps whatever group number the most recent
    False bar established) -- so the False-run's peak length, found via
    _run_length(~level_ok) same as _run_length(level_ok) finds the True-run's
    own, sits in the SAME group as the True-run it precedes, and
    groupby(...).transform("max") broadcasts that one peak value across
    every bar of the True-run it belongs to."""
    groups = (~level_ok).cumsum()
    run_length = level_ok.groupby(groups).cumsum()
    confirmed = run_length.where(level_ok, 0) == confirm_bars
    saw_a_real_crossing = groups > 0
    result = confirmed & saw_a_real_crossing
    if prior_confirm_bars:
        prior_run_length = _run_length(~level_ok).groupby(groups).transform("max")
        result = result & (prior_run_length >= prior_confirm_bars)
    return result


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
    # Only meaningful for "cross-above"/"cross-below" (see __post_init__): a
    # second, backward-looking requirement on top of confirm_bars -- the
    # opposite-side run immediately BEFORE this crossing (level_ok False,
    # i.e. on the other side of the same `value`) must itself have lasted
    # at least this many bars. E.g. RSI below 30 for >= 3 bars, THEN
    # crossing above 30, confirmed for confirm_bars more. 0 (the default)
    # means off -- any crossing counts, however brief the run before it,
    # unchanged from before this field existed. See _confirm_cross.
    prior_confirm_bars: int = 0
    # Only meaningful for "above"/"below": forces the SUSTAINED (_confirm_hold)
    # reading instead of the default PULSE (_confirm_run) one -- e.g. to keep
    # a threshold condition eligible for as long as it holds, so ANDing it
    # with an independently-timed slope condition (always sustained itself,
    # see _SLOPE_CONDITIONS below) doesn't miss a bar where both are true
    # just because they didn't first become true on the exact same bar.
    # False (unchanged default behavior) unless set -- only matters once
    # this condition is combined with another one in the same `require` list.
    sustained: bool = False
    enabled: bool = True
    # A toggle, not a delete -- same convention as IndicatorRequirement.enabled
    # one level up. A disabled Condition is dropped entirely from its parent
    # IndicatorRequirement's AND (see IndicatorRequirement.trigger/describe/
    # describe_config/reference_lines), not neutralized to True or False --
    # if every Condition in one `require` list ends up disabled, the whole
    # IndicatorRequirement counts as inactive too (see its own is_active).

    def __post_init__(self) -> None:
        if self.condition not in _CONDITIONS:
            raise ValueError(f"Unknown condition '{self.condition}'. Valid: {', '.join(sorted(_CONDITIONS))}")
        if self.confirm_bars < 1:
            raise ValueError("confirm_bars must be >= 1")
        if self.prior_confirm_bars < 0:
            raise ValueError("prior_confirm_bars must be >= 0")
        if self.prior_confirm_bars and self.condition not in _CROSS_CONDITIONS:
            raise ValueError(f"prior_confirm_bars only applies to cross-above/cross-below, not '{self.condition}' -- omit it")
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
            step_ok = step >= 0 if self.condition == "positive-slope" else step <= 0
            return _confirm_hold(step_ok, self.confirm_bars)
        level_ok = compare_line > self.value if self.condition in ("cross-above", "above") else compare_line < self.value
        if self.condition in _THRESHOLD_CONDITIONS:
            if self.sustained:
                return _confirm_hold(level_ok, self.confirm_bars)
            if self.confirm_bars == 1:
                return level_ok
            return _confirm_run(level_ok, self.confirm_bars)
        # cross-above/cross-below: fires confirm_bars bars after a GENUINE,
        # OBSERVED crossing (level_ok actually transitioning from False to
        # True somewhere in this series) -- confirm_bars=1 (the default) is
        # just the single-bar-edge case of this. Deliberately NOT the same
        # as "above"/"below" + confirm_bars, which (via _confirm_run) will
        # still fire off a run that's already True on bar 1 of the series
        # with no real predecessor to confirm anything crossed -- cross-above
        # requires an actually-observed crossing, so that same leading run
        # never fires here, no matter how long it holds (confirmed with the
        # user: "already above from day 1" must not count as a crossing).
        return _confirm_cross(level_ok, self.confirm_bars, self.prior_confirm_bars)

    def _bars_suffix(self) -> str:
        return f" for {self.confirm_bars} bars in a row" if self.confirm_bars > 1 else ""

    def _prior_bars_suffix(self) -> str:
        if not self.prior_confirm_bars:
            return ""
        opposite = "below" if self.condition == "cross-above" else "above"
        return f" (preceded by >= {self.prior_confirm_bars} bars {opposite})"

    def describe(self, compare_line: pd.Series, chart_line: pd.Series, t: pd.Timestamp, value_unit: str) -> str:
        label = _CONDITION_LABELS[self.condition]
        if self.condition in _SLOPE_CONDITIONS:
            return f"{label}{self._bars_suffix()} (={chart_line.loc[t]:.2f})"
        return f"{label} {self.value:g}{value_unit}{self._bars_suffix()}{self._prior_bars_suffix()} (={compare_line.loc[t]:.2f})"

    def describe_config(self, value_unit: str) -> str:
        """Same wording as describe(), minus the per-bar computed value --
        for a static, bar-independent summary (e.g. the header pill), not
        tied to any one point in the backtest."""
        label = _CONDITION_LABELS[self.condition]
        if self.condition in _SLOPE_CONDITIONS:
            return f"{label}{self._bars_suffix()}"
        return f"{label} {self.value:g}{value_unit}{self._bars_suffix()}{self._prior_bars_suffix()}"


@dataclass
class IndicatorRequirement:
    """One indicator instance (e.g. SMA(200)) plus every Condition that must
    ALL hold against it -- the actual unit IndicatorThresholdStrategy's
    buy_conditions/sell_conditions lists are made of, built directly from a
    plain dict in a YAML/TOML strategy config, so a new indicator+rule
    combination is config, not a new Strategy subclass.

    require's own conditions are always ANDed together (there's no
    realistic case for "SMA above 0.8% OR SMA has a positive slope" on the
    SAME indicator instance) -- OR/AND between DIFFERENT indicators belongs
    either across the whole buy_conditions/sell_conditions list (via
    IndicatorThresholdStrategy's own buy_combine/sell_combine) or scoped to
    just a few of them (via an {"or": [...]}/{"and": [...]} group, see
    OrGroup/AndGroup below)."""

    indicator: str
    indicator_period: int = 14
    # Unused (left at its default) for indicator="drawdown" -- drawdown is
    # measured against a running all-time-high, not a windowed lookback, so
    # it has no period to configure. See _compare_series/display_name.
    require: list[dict] = field(default_factory=list)
    enabled: bool = True
    # A toggle, not a delete -- leaves indicator/indicator_period/require in
    # place so a requirement can be switched off without losing its
    # configured values (same "enabled: false" convention already used for
    # trailing_stop/entry_stop/early_profit_guard). Governs whether this
    # requirement contributes to trigger combination, warmup sizing, and the
    # header pill summary -- NOT whether its line is drawn on the chart, see
    # show_on_chart below for that (confirmed with the user: wanting to SEE
    # a disabled indicator is a real, separate need from wanting it to
    # affect decisions). See is_active below and
    # IndicatorThresholdStrategy.generate_signals's own filtering.
    show_on_chart: bool = True
    # Independent of `enabled` on purpose -- a disabled indicator still
    # draws its line/reference-lines by default (so you can SEE what it
    # would have been doing without it affecting the strategy), and
    # conversely an ENABLED indicator can be hidden from the chart too if
    # it's just cluttering the view. Only affects
    # IndicatorThresholdStrategy's chart-series/reference-line building
    # (see its own _flatten calls) -- never trigger/warmup/pill logic.

    symbol: str | None = None
    # Which universe symbol this requirement's indicator is computed against.
    # Unused by IndicatorThresholdStrategy (always None there) -- it only
    # ever has one traded symbol and passes that symbol's own `bars`
    # straight into trigger()/describe()/chart_series() itself, ignoring
    # this field entirely. TacticalAllocationStrategy is what actually reads
    # it (see tactical_allocation.py's prepare_universe): an allocation
    # state's `when` clause needs to pin an indicator to one specific reference symbol
    # (e.g. "SPY below its own SMA(200)") independent of which candidate
    # symbol is currently being scored, since there IS no single "current"
    # symbol the way IndicatorThresholdStrategy has one.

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
        against -- RSI's own 0-100 line, price's percent distance from its
        own SMA, or price's percent distance below its own running
        all-time-high (drawdown -- 0 at a new high, negative underwater)."""
        if self.indicator == "rsi":
            return rsi(bars.closes, self.indicator_period)
        if self.indicator == "drawdown":
            return drawdown_from_peak(bars.closes)
        sma_line = sma(bars.closes, self.indicator_period)
        return (bars.closes - sma_line) / sma_line * 100

    def chart_series(self, bars: BarSeries) -> pd.Series:
        """What gets drawn on the chart -- same as _compare_series for rsi
        (it IS the 0-100 oscillator) and drawdown (already the exact
        quantity worth plotting, no separate raw/percent split the way SMA
        has), but the raw SMA line ($) rather than the percent-distance
        number for sma, since the actual moving average overlaid on price is
        far more legible than a squiggly percent-distance line would be.
        Also what a slope condition's own trend check runs against (see
        Condition.trigger()) -- the raw line's own direction, e.g. whether
        the SMA itself is trending up, NOT the direction of the
        %-distance-from-price value _compare_series uses, which is a
        different quantity entirely."""
        if self.indicator in ("rsi", "drawdown"):
            return self._compare_series(bars)
        return sma(bars.closes, self.indicator_period)

    @property
    def is_secondary(self) -> bool:
        """True for oscillator-type indicators (fixed/bounded own scale, own
        subplot row) -- rsi (0-100) and drawdown (<=0, unbounded below but
        never positive, nothing like price's own $ scale) -- False for
        indicators sharing price's own $ scale (sma)."""
        return self.indicator in ("rsi", "drawdown")

    @property
    def is_active(self) -> bool:
        """Duck-typed with OrGroup.is_active/AndGroup.is_active below --
        lets a caller holding a plain _Requirement (IndicatorRequirement |
        OrGroup | AndGroup) check whether it currently contributes
        anything, without an isinstance check of its own. False if this
        requirement's own `enabled` is off, OR if every one of its
        conditions is individually disabled -- a `require` list with
        nothing left enabled has nothing to check, so the whole requirement
        counts as inactive too, same as if `enabled: false` had been set
        directly on it."""
        return self.enabled and any(c.enabled for c in self.conditions)

    @property
    def display_name(self) -> str:
        # drawdown ignores indicator_period entirely (it's a running
        # all-time-high, not a windowed lookback -- see
        # drawdown_from_peak/_compare_series) -- the "(N)" suffix would
        # misleadingly imply it's configurable when it's just the dataclass
        # field's own unused default.
        if self.indicator == "drawdown":
            return "DRAWDOWN"
        return f"{self.indicator.upper()}({self.indicator_period})"

    @property
    def _value_unit(self) -> str:
        return "%" if self.indicator in _PERCENT_INDICATORS else ""

    @property
    def confirm_bars_needed(self) -> int:
        """The largest confirm_bars (+ prior_confirm_bars, for a condition
        that has one -- it needs that many EXTRA bars of history behind the
        crossing too) any of this indicator's own ENABLED conditions needs
        -- see IndicatorThresholdStrategy.warmup_bars. A disabled condition
        needs no warmup either, same as a disabled IndicatorRequirement
        (see _flatten)."""
        return max((c.confirm_bars + c.prior_confirm_bars for c in self.conditions if c.enabled), default=0)

    def trigger(self, bars: BarSeries) -> pd.Series:
        compare_line = self._compare_series(bars)
        chart_line = self.chart_series(bars)
        result = None
        for c in self.conditions:
            if not c.enabled:
                continue
            t = c.trigger(compare_line, chart_line)
            result = t if result is None else (result & t)
        # Only reached if every condition is disabled -- callers are
        # expected to check is_active first, but falls back to
        # "never triggers" rather than returning None (see OrGroup.trigger's
        # identical fallback).
        return result if result is not None else pd.Series(False, index=bars.df.index)

    def describe(self, bars: BarSeries, t: pd.Timestamp) -> str:
        compare_line = self._compare_series(bars)
        chart_line = self.chart_series(bars)
        parts = [c.describe(compare_line, chart_line, t, self._value_unit) for c in self.conditions if c.enabled]
        return f"{self.display_name}: " + " AND ".join(parts)

    def describe_config(self) -> str:
        parts = [c.describe_config(self._value_unit) for c in self.conditions if c.enabled]
        return f"{self.display_name}: " + " AND ".join(parts)

    def reference_lines(self) -> list[tuple[float, str]]:
        """Threshold levels worth drawing as horizontal reference lines on
        this indicator's own chart row -- one per above/below/cross_*
        condition (a slope condition has no fixed level to draw, its value
        is always None). A repeated level only draws once. Skips disabled
        conditions -- a threshold that's turned off doesn't get a line."""
        lines: list[tuple[float, str]] = []
        for c in self.conditions:
            if not c.enabled or c.condition in _SLOPE_CONDITIONS:
                continue
            pair = (c.value, f"{c.value:g}")
            if pair not in lines:
                lines.append(pair)
        return lines


@dataclass
class OrGroup:
    """Two or more requirements -- each one an IndicatorRequirement, or
    itself an OrGroup/AndGroup -- wrapped as a single item inside a
    buy_conditions/sell_conditions list -- ANY of them firing counts as one
    combined trigger for that item, so a list can mix AND (the list's own
    buy_combine/sell_combine, applied between this group and any other
    items in the list) with OR (within this group) instead of
    buy_combine/sell_combine="any" being the only way to get OR at all.
    Nesting an AndGroup as one of this group's own children is what lets a
    single OR branch require multiple DIFFERENT indicators together, e.g.
    "(SMA above 0.5%) OR (RSI cross-above 30 AND SMA above 0.5%)" -- see
    AndGroup.

    Built from a {"or": [<requirement dict>, ...]} list entry rather than a
    dataclass field named `or`, since `or` is a Python keyword -- see
    _build_requirement (in indicator_threshold.py) for where that dict, and
    any "and"/"or" dicts nested inside it, are recursively recognized and
    turned into this."""

    requirements: list["IndicatorRequirement | OrGroup | AndGroup"]

    def __post_init__(self) -> None:
        if len(self.requirements) < 2:
            raise ValueError("an 'or' group needs at least 2 requirements")

    @property
    def is_active(self) -> bool:
        """True as long as AT LEAST ONE child is still active -- disabling
        every child (or, for a child that's itself a group, exhausting its
        own is_active) is equivalent to disabling the whole group, without
        this needing its own separate enabled field. Duck-typed via
        is_active rather than checking `.enabled` directly, since a child
        here can be an IndicatorRequirement, OrGroup, or AndGroup -- only
        IndicatorRequirement has `enabled` as a plain field, the other two
        compute it the same way this property does."""
        return any(r.is_active for r in self.requirements)

    def trigger(self, bars: BarSeries) -> pd.Series:
        result = None
        for r in self.requirements:
            if not r.is_active:
                continue
            t = r.trigger(bars)
            result = t if result is None else (result | t)
        # Only reached if every child is inactive -- callers are expected to
        # check is_active first (see IndicatorThresholdStrategy.generate_signals),
        # but falls back to "never triggers" rather than returning None.
        return result if result is not None else pd.Series(False, index=bars.df.index)

    def describe(self, bars: BarSeries, t: pd.Timestamp) -> str:
        return "(" + " OR ".join(r.describe(bars, t) for r in self.requirements if r.is_active) + ")"

    def describe_config(self) -> str:
        return "(" + " OR ".join(r.describe_config() for r in self.requirements if r.is_active) + ")"


@dataclass
class AndGroup:
    """Mirrors OrGroup in every respect except the join: ALL of its
    requirements must fire for this item to count as one combined trigger,
    instead of ANY. Exists so a single OR branch (or any group) can require
    multiple DIFFERENT indicators together -- e.g. "RSI cross-above 30 AND
    SMA above 0.5%" as one branch of an outer OR -- which plain AND-across-
    the-whole-list (buy_combine/sell_combine="all") can't express on its
    own, since that ANDs every item in the list, not just a couple of them
    scoped inside one OR branch.

    Built from an {"and": [<requirement dict>, ...]} list entry, exactly
    like OrGroup's own {"or": [...]} -- see _build_requirement (in
    indicator_threshold.py) for where either shape, including arbitrary
    nesting of one inside the other, is recognized and turned into this."""

    requirements: list["IndicatorRequirement | OrGroup | AndGroup"]

    def __post_init__(self) -> None:
        if len(self.requirements) < 2:
            raise ValueError("an 'and' group needs at least 2 requirements")

    @property
    def is_active(self) -> bool:
        """Same ANY-based rule as OrGroup.is_active, not an ALL-based one --
        is_active answers "is there still something here to check", not
        "would this group currently evaluate true". Disabling one child
        just drops it from the AND (mirroring how a disabled Condition
        drops out of IndicatorRequirement's own AND, see
        IndicatorRequirement.trigger); only if EVERY child is inactive does
        the whole group have nothing left to check."""
        return any(r.is_active for r in self.requirements)

    def trigger(self, bars: BarSeries) -> pd.Series:
        result = None
        for r in self.requirements:
            if not r.is_active:
                continue
            t = r.trigger(bars)
            result = t if result is None else (result & t)
        # Only reached if every child is inactive -- callers are expected to
        # check is_active first, but falls back to "never triggers" rather
        # than returning None (see OrGroup.trigger's identical fallback).
        return result if result is not None else pd.Series(False, index=bars.df.index)

    def describe(self, bars: BarSeries, t: pd.Timestamp) -> str:
        return "(" + " AND ".join(r.describe(bars, t) for r in self.requirements if r.is_active) + ")"

    def describe_config(self) -> str:
        return "(" + " AND ".join(r.describe_config() for r in self.requirements if r.is_active) + ")"
