from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from praxfolio.data.macro import MACRO_LABELS, macro_series_aligned
from .state_config import normalize_state_params
from praxfolio.indicators import rsi as compute_rsi
from praxfolio.indicators import sma as compute_sma
from praxfolio.models import BarSeries

from .base import Signals, Strategy
from .conditions import Condition, IndicatorRequirement

if TYPE_CHECKING:
    from praxfolio.backtest.entry_stop import EntryStop
    from praxfolio.backtest.reentry_policy import ReentryPolicy
    from praxfolio.backtest.trailing_stop import TrailingStop

CASH = "CASH"
# A reserved candidates value, not a real ticker -- {"candidates": [CASH]}
# means "hold nothing here, earn the engine's own cash_yield_percent"
# (BacktestEngine's account-wide idle-cash assumption), same as what
# already happens on any bar where no state matches at all. The two are
# semantically identical (both resolve to the empty-frozenset `selection`,
# see _pick_candidates) -- CASH just makes it an explicit, readable choice
# instead of an implicit fallthrough gap, for states that need to name a
# "go flat" outcome directly rather than relying on nothing else matching
# (e.g. a risk-off state ordered ABOVE an unconditional TQQQ fallback --
# see tactical_allocation_margin_debt_dma200.yaml's own grace-period
# states). Deliberately not a real symbol -- there's no BarSeries to fetch
# for it, so it must never appear in a backtest's own `symbols` list.
_SELECT_METHODS = {"momentum"}
_SELECT_DIRECTIONS = {"strongest", "weakest"}
_BREADTH_INDICATORS = {"rsi", "sma"}

# A "part" is (text, kind) where kind is "symbol", "indicator", "default", or
# plain "text" -- charts/equity.py's own pipeline diagram styles each kind
# differently (see _condition_parts_html there) so an indicator name and a
# ticker symbol are never visually confusable, even inside the same
# condition string. Kept here (not built as an already-formatted string)
# specifically so the chart layer never has to reverse-engineer which
# substring is which via regex/guessing.
_Parts = list[tuple[str, str]]


def _symbol_parts(symbols: list[str]) -> _Parts:
    parts: _Parts = []
    for i, sym in enumerate(symbols):
        if i:
            parts.append(("/", "text"))
        parts.append((sym, "symbol"))
    return parts


@dataclass
class _BreadthGate:
    """A `when` clause spanning a BASKET of symbols rather than one --
    e.g. "average RSI(10) across [TECL, SOXL, SPXL, LABU] > 80" as a proxy
    for "many leveraged funds look hot". Average, not a count/fraction-
    above-threshold, is the chosen aggregation -- simplest to reason about,
    and a smoothly rising average already captures "most of the basket is
    extended" well enough for a first pass; swap in a count-based mode
    later if average proves too smooth to catch a basket where just a
    couple of members spike hard while the rest stay calm.

    Reuses Condition (the exact above/below/cross-*/slope vocabulary
    IndicatorThresholdStrategy's own require lists use, see conditions.py)
    against the aggregated line -- compare_line and chart_line are the same
    series here (true for rsi; sma's raw $ line is basket-incomparable
    across different-priced symbols, so only rsi is really meaningful for
    breadth today, though sma is still accepted for a slope-only check)."""

    symbols: list[str]
    indicator: str
    indicator_period: int
    conditions: list[Condition]

    def __post_init__(self) -> None:
        if self.indicator not in _BREADTH_INDICATORS:
            raise ValueError(f"Unknown breadth indicator '{self.indicator}'. Valid: {', '.join(sorted(_BREADTH_INDICATORS))}")
        if not self.symbols:
            raise ValueError("a breadth 'when' clause needs at least one symbol")
        if not self.conditions:
            raise ValueError("a breadth 'when' clause needs at least one require entry")

    @property
    def confirm_bars_needed(self) -> int:
        return max((c.confirm_bars + c.prior_confirm_bars for c in self.conditions if c.enabled), default=0)

    def trigger(self, universe: dict[str, BarSeries], calendar: pd.Index) -> pd.Series:
        line_fn = compute_rsi if self.indicator == "rsi" else compute_sma
        lines = [
            line_fn(universe[sym].closes, self.indicator_period).reindex(calendar).ffill() for sym in self.symbols
        ]
        agg = pd.concat(lines, axis=1).mean(axis=1)
        result = None
        for c in self.conditions:
            if not c.enabled:
                continue
            t = c.trigger(agg, agg)
            result = t if result is None else (result & t)
        return result if result is not None else pd.Series(False, index=calendar)

    def condition_parts(self) -> _Parts:
        value_unit = "%" if self.indicator == "sma" else ""
        indicator_label = f"{self.indicator.upper()}({self.indicator_period})"
        condition_text = " AND ".join(c.describe_config(value_unit) for c in self.conditions if c.enabled)
        return [
            ("Average ", "text"), (indicator_label, "indicator"), (" across ", "text"),
            *_symbol_parts(self.symbols),
            (f": {condition_text}", "text"),
        ]

    def describe(self, universe: dict[str, BarSeries], calendar: pd.Index, t: pd.Timestamp) -> str:
        """Same wording as condition_parts(), but with the actual computed
        value at `t` appended (via Condition.describe, same as
        IndicatorRequirement.describe's own per-bar reading) -- for a trade's
        buy/sell reason, where WHY this bar matched matters, not just the
        static rule."""
        line_fn = compute_rsi if self.indicator == "rsi" else compute_sma
        lines = [
            line_fn(universe[sym].closes, self.indicator_period).reindex(calendar).ffill() for sym in self.symbols
        ]
        agg = pd.concat(lines, axis=1).mean(axis=1)
        value_unit = "%" if self.indicator == "sma" else ""
        indicator_label = f"{self.indicator.upper()}({self.indicator_period})"
        condition_text = " AND ".join(c.describe(agg, agg, t, value_unit) for c in self.conditions if c.enabled)
        return f"Average {indicator_label} across {', '.join(self.symbols)}: {condition_text}"


@dataclass
class _CompareGate:
    """A `when` clause that's a RELATIVE comparison between two baskets'
    own trailing momentum -- e.g. "Tech (QQQ) stronger than managed futures
    (KMLM) over the last 10 bars" -- rather than an absolute threshold on
    one. `a`/`b` are each a basket (equal-weight mean pct_change if more
    than one symbol) so a single strategy vs strategy comparison and a
    basket vs basket one use the same code path."""

    a: list[str]
    b: list[str]
    window: int = 10

    def __post_init__(self) -> None:
        if not self.a or not self.b:
            raise ValueError("a compare 'when' clause needs at least one symbol on each side (a and b)")
        if self.window < 1:
            raise ValueError("compare window must be >= 1")

    def trigger(self, universe: dict[str, BarSeries], calendar: pd.Index) -> pd.Series:
        def basket_momentum(symbols: list[str]) -> pd.Series:
            rets = pd.concat(
                [universe[sym].closes.pct_change(self.window).reindex(calendar).ffill() for sym in symbols], axis=1
            )
            return rets.mean(axis=1)

        return basket_momentum(self.a) > basket_momentum(self.b)

    def condition_parts(self) -> _Parts:
        # Spelled out as an explicit metric + comparison, not "A stronger
        # than B" -- "stronger"/"weaker" on their own don't say WHAT is
        # being compared (confirmed confusing without it). This states the
        # metric once (trailing self.window-bar return) up front, then the
        # comparison is a plain ">".
        return [
            (f"{self.window}-bar return: ", "text"),
            *_symbol_parts(self.a),
            (" > ", "text"),
            *_symbol_parts(self.b),
        ]

    def describe(self, universe: dict[str, BarSeries], calendar: pd.Index, t: pd.Timestamp) -> str:
        """Same wording as condition_parts(), but with each side's actual
        trailing return at `t` substituted in, e.g. "10-bar return: QQQ
        +3.2% > KMLM -1.1%" -- see _BreadthGate.describe's own docstring for
        why (a trade's buy/sell reason needs the computed value, not just
        the static rule)."""
        def basket_momentum(symbols: list[str]) -> pd.Series:
            rets = pd.concat(
                [universe[sym].closes.pct_change(self.window).reindex(calendar).ffill() for sym in symbols], axis=1
            )
            return rets.mean(axis=1)

        a_value = basket_momentum(self.a).loc[t]
        b_value = basket_momentum(self.b).loc[t]
        return (
            f"{self.window}-bar return: {'/'.join(self.a)} {a_value:+.1%} > {'/'.join(self.b)} {b_value:+.1%}"
        )


@dataclass
class _MacroGate:
    """A `when` clause gated on an external, non-price MACRO series (e.g.
    FINRA aggregate margin debt) rather than anything derived from a
    symbol's own bars -- unlike IndicatorRequirement/_BreadthGate/
    _CompareGate, which all read from the traded universe's own BarSeries,
    this reads from praxfolio.data.macro's own registry (see
    macro_series_aligned). Reuses the same Condition vocabulary (above/
    below/cross-*/slope) against the named series, exactly like
    _BreadthGate does against its own aggregated line."""

    series: str
    conditions: list[Condition]

    def __post_init__(self) -> None:
        if self.series not in MACRO_LABELS:
            raise ValueError(f"Unknown macro series '{self.series}'. Valid: {', '.join(sorted(MACRO_LABELS))}")
        if not self.conditions:
            raise ValueError("a macro 'when' clause needs at least one require entry")

    @property
    def confirm_bars_needed(self) -> int:
        return max((c.confirm_bars + c.prior_confirm_bars for c in self.conditions if c.enabled), default=0)

    def trigger(self, universe: dict[str, BarSeries], calendar: pd.Index) -> pd.Series:
        line = macro_series_aligned(self.series, calendar)
        result = None
        for c in self.conditions:
            if not c.enabled:
                continue
            t = c.trigger(line, line)
            result = t if result is None else (result & t)
        return result if result is not None else pd.Series(False, index=calendar)

    def condition_parts(self) -> _Parts:
        condition_text = " AND ".join(c.describe_config("%") for c in self.conditions if c.enabled)
        return [(MACRO_LABELS[self.series], "indicator"), (f": {condition_text}", "text")]

    def describe(self, universe: dict[str, BarSeries], calendar: pd.Index, t: pd.Timestamp) -> str:
        line = macro_series_aligned(self.series, calendar)
        condition_text = " AND ".join(c.describe(line, line, t, "%") for c in self.conditions if c.enabled)
        return f"{MACRO_LABELS[self.series]}: {condition_text}"


_Gate = IndicatorRequirement | _BreadthGate | _CompareGate | _MacroGate
# One state's `when` used to be exactly one of these (or none, the
# unconditional fallback) -- now a LIST of them, ANDed together, so a state
# can require e.g. "SPY confirmed bull regime AND TQQQ RSI oversold" at
# once instead of just the single-gate version of either alone. This is the
# generalization this file's own docstring (and the composer_og_best_tqqq
# example's header comment) used to call out as a known gap: "the engine's
# `when` clause is single-indicator only... approximated via ordered
# fallthrough instead." A one-element list behaves identically to the old
# single-gate shape (see _parse_gates), so every existing config keeps
# working unchanged.


def _gate_trigger(gate: _Gate, universe: dict[str, BarSeries], calendar: pd.Index) -> pd.Series:
    if isinstance(gate, IndicatorRequirement):
        if gate.symbol not in universe:
            raise ValueError(f"Signal symbol '{gate.symbol}' must be in the backtest universe")
        return gate.trigger(universe[gate.symbol]).reindex(calendar, fill_value=False)
    return gate.trigger(universe, calendar)  # _BreadthGate | _CompareGate share this same signature


def _gate_condition_parts(gate: _Gate) -> _Parts:
    if isinstance(gate, IndicatorRequirement):
        return [(gate.symbol, "symbol"), (": ", "text"), (gate.describe_config(), "indicator")]
    return gate.condition_parts()


def _gate_describe(gate: _Gate, universe: dict[str, BarSeries], calendar: pd.Index, t: pd.Timestamp) -> str:
    if isinstance(gate, IndicatorRequirement):
        return gate.describe(universe[gate.symbol], t)
    return gate.describe(universe, calendar, t)


def _parse_gate(state_name: str, raw: dict) -> _Gate:
    """One entry of a state's `when` list (or its bare single-dict form,
    already normalized to a 1-element list by the caller) -- dispatches to
    whichever of the three gate shapes it matches, same rules as before
    this file supported ANDing more than one together."""
    raw = dict(raw)
    if "compare" in raw:
        return _CompareGate(**raw["compare"])
    if "macro" in raw:
        require = raw.pop("require", [])
        return _MacroGate(series=raw["macro"], conditions=[Condition(**c) for c in require])
    if "symbols" in raw:
        require = raw.pop("require", [])
        return _BreadthGate(
            symbols=raw["symbols"],
            indicator=raw.get("indicator", "rsi"),
            indicator_period=raw.get("indicator_period", 14),
            conditions=[Condition(**c) for c in require],
        )
    requirement = IndicatorRequirement(**raw)
    if requirement.symbol is None:
        raise ValueError(f"state '{state_name}' 'when' clause needs an explicit 'symbol'")
    return requirement


@dataclass
class _AllocationState:
    """One parsed entry of TacticalAllocationStrategy's own `states` list --
    see that class's own docstring for the YAML shape this is built from.
    `gates` (possibly empty, meaning "always matches") are ANDed together --
    see TacticalAllocationStrategy.__post_init__/_parse_gates for how a raw
    `when` dict-or-list is parsed into this list."""

    name: str
    candidates: list[str]
    gates: list[_Gate]
    select_direction: str
    select_count: int
    select_window: int
    release_gates: list[_Gate] = field(default_factory=list)

    def matches(self, universe: dict[str, BarSeries], calendar: pd.Index) -> pd.Series:
        if not self.gates:
            return pd.Series(True, index=calendar)  # no `when` at all -- unconditional catch-all
        result = _gate_trigger(self.gates[0], universe, calendar)
        for gate in self.gates[1:]:
            result = result & _gate_trigger(gate, universe, calendar)
        return result

    @property
    def is_fallback(self) -> bool:
        """True for a state with no `when` at all (always matches) -- see
        matches() above. Read by charts/equity.py's own tactical-allocation
        pipeline diagram to decide whether it needs to draw a trailing
        implicit "cash" node (only when the LAST state can still fail to
        match, i.e. isn't already a fallback itself)."""
        return not self.gates

    def condition_parts(self) -> _Parts:
        if not self.gates:
            # No `when` at all -- this state is the unconditional catch-all
            # (see is_fallback/matches above). "DEFAULT" is its own "kind"
            # (not "text") so the chart layer can badge it distinctly --
            # the direct answer to "what happens if nothing above matched".
            return [("DEFAULT", "default"), (" — always matches (nothing earlier fired)", "text")]
        parts: _Parts = []
        for i, gate in enumerate(self.gates):
            if i:
                parts.append((" AND ", "text"))
            parts.extend(_gate_condition_parts(gate))
        if self.release_gates:
            parts.append((" · Remains active until release: ", "text"))
            for i, gate in enumerate(self.release_gates):
                if i:
                    parts.append((" → then on a later bar ", "text"))
                parts.extend(_gate_condition_parts(gate))
        return parts

    def describe(self, universe: dict[str, BarSeries], calendar: pd.Index, t: pd.Timestamp) -> str:
        """Same wording as condition_parts(), but with the actual computed
        value(s) at `t` substituted in -- what a trade's buy/sell reason
        needs (WHY this specific bar matched), vs. condition_parts()'s
        static, bar-independent rule (used by the chart's pipeline diagram
        instead)."""
        if not self.gates:
            return "DEFAULT -- always matches (nothing earlier fired)"
        return " AND ".join(_gate_describe(gate, universe, calendar, t) for gate in self.gates)

    def pick_description(self) -> str:
        """Plain-text mirror of pick_parts() for a buy/sell reason string --
        empty for a single-candidate state (the symbol name alone, already
        stated in the surrounding sentence, says everything there is to
        say), else the same "highest/lowest N-bar return(s) among ..."
        rule pick_parts() renders for the chart, parenthesized so it reads
        as an aside onto whichever sentence names the actual chosen
        symbol(s)."""
        if len(self.candidates) == 1:
            return ""
        superlative = "highest" if self.select_direction == "strongest" else "lowest"
        metric = f"{self.select_window}-bar return" + ("s" if self.select_count > 1 else "")
        count_prefix = f"{self.select_count} " if self.select_count > 1 else ""
        return f" ({count_prefix}{superlative} {metric} among {', '.join(self.candidates)})"

    def pick_parts(self) -> _Parts:
        if len(self.candidates) == 1:
            return [(self.candidates[0], "symbol")]
        # "strongest"/"weakest" alone don't say what's being measured
        # (confirmed confusing) -- spelled out as the actual metric
        # (trailing select_window-bar return) plus "highest"/"lowest",
        # instead of a bare adjective.
        superlative = "highest" if self.select_direction == "strongest" else "lowest"
        metric = f"{self.select_window}-bar return" + ("s" if self.select_count > 1 else "")
        count_prefix = f"{self.select_count} " if self.select_count > 1 else ""
        return [
            (f"{count_prefix}{superlative} {metric} among ", "text"),
            *_symbol_parts(self.candidates),
        ]


@dataclass
class TacticalAllocationStrategy(Strategy):
    """Config-driven generalization of ComposerHolyGrailStrategy's own
    hardcoded 6-ETF rotation: an ORDERED list of allocation `states`, each
    gated by a `when` clause and pointing at a `candidates` list + a
    `select` rule for picking among them. A new allocation idea is a YAML
    edit, not a new Strategy subclass.

    Evaluated top-to-bottom, FIRST matching state wins for each bar (like a
    Python if/elif chain) -- not last-match-wins, which is what
    ComposerHolyGrailStrategy's own .mask() chaining does instead. A state
    may omit `when` entirely to mean "always matches" (a catch-all, useful
    as the last entry); if no state matches a given bar at all, the
    strategy holds nothing that bar (flat/cash) -- it does NOT carry the
    previous bar's pick forward.

    `when` is a single gate, or a LIST of gates ANDed together (e.g. "SPY
    confirmed bull regime AND TQQQ RSI oversold" -- gating a leveraged-bull
    dip-buy on the broader regime too, not just the dip alone). Each gate is
    exactly ONE of four shapes (still no OR across gates -- add that
    generalization if/when a real config needs it):
      - {symbol, indicator, indicator_period, require: [...]} -- single-
        symbol threshold/crossing/slope, same IndicatorRequirement
        IndicatorThresholdStrategy's own buy/sell conditions use.
      - {symbols: [...], indicator, indicator_period, require: [...]} --
        _BreadthGate: the SAME require vocabulary, evaluated against the
        basket's own average indicator line instead of one symbol's.
      - {compare: {a: [...], b: [...], window}} -- _CompareGate: basket A's
        trailing momentum vs basket B's, no absolute threshold at all.
      - {macro: <name>, require: [...]} -- _MacroGate: the SAME require
        vocabulary, evaluated against a named external macro series (see
        praxfolio.data.macro.MACRO_SERIES) instead of anything derived from
        the traded universe's own bars -- e.g. {macro: finra_margin_debt_yoy,
        require: [{condition: above, value: 50}]} for "FINRA aggregate
        margin debt up >50% year-over-year."

    `candidates` is a list, not one hardcoded ticker: `select` ranks them
    by trailing `select_window`-bar momentum and holds the top
    (direction: strongest, the default) or bottom (weakest) `count` of them
    -- count > 1 holds more than one candidate simultaneously (see
    position_size_fraction for how that's budgeted). direction: weakest is
    a deliberate mean-reversion/laggard pick, not a bug -- e.g. "buy the 2
    biggest laggards of this basket, expecting them to catch up."

    Legacy `hibernation` input is converted to an ordinary state with release steps
    after the signal asset closes more than `threshold_percent` above its
    `window`-bar SMA. Unlike the allocation rows, this regime remembers the
    exit: it only resets after a later below-SMA close and a fresh above-SMA
    close. Disabled by default; built from supplied history without lookahead.

    `candidates: [CASH]` (see the CASH constant above) is the one exception:
    a reserved keyword, not a real ticker, meaning "hold nothing, just earn
    the engine's own cash_yield_percent" -- for a state that needs to name
    an explicit go-flat outcome (rather than an ETF surrogate like a
    T-bill fund, which still carries its own price risk) without relying on
    "no state matched this bar," which some designs can't use directly
    (e.g. when a later, less-restrictive state needs to be the unconditional
    fallback instead -- see tactical_allocation_margin_debt_dma200.yaml).
    """

    states: list[dict] = field(default_factory=list)
    cash_buffer_percent: float = 0.0
    hibernation: dict = field(default_factory=dict)

    entry_stop: EntryStop | None = None
    trailing_stop: TrailingStop | None = None
    reentry_policy: ReentryPolicy | None = None

    def __post_init__(self) -> None:
        self.states = normalize_state_params({'states': self.states, 'hibernation': self.hibernation})['states']
        self.hibernation = {}  # legacy input only; all behavior now belongs to states
        if not self.states:
            raise ValueError("states must have at least one entry")
        if not 0 <= self.cash_buffer_percent < 100:
            raise ValueError("cash_buffer_percent must be in [0, 100)")

        parsed: list[_AllocationState] = []
        for raw in self.states:
            raw = dict(raw)  # never mutate the caller's own dict/config
            name = raw.pop("name", None)
            if not name:
                raise ValueError("every state needs a 'name'")
            candidates = raw.pop("candidates", None)
            if not candidates:
                raise ValueError(f"state '{name}' needs at least one candidate symbol")
            if CASH in candidates and list(candidates) != [CASH]:
                raise ValueError(f"state '{name}': {CASH} can't be mixed with real symbols -- use it alone")
            when = raw.pop("when", None)
            select = raw.pop("select", {})
            release = raw.pop("release", [])
            if raw:
                raise ValueError(f"state '{name}' has unknown field(s): {', '.join(raw)}")

            # `when` is either a single gate dict (the original shape,
            # every existing config) or a list of them, ANDed together --
            # normalized to a list here so _parse_gate below handles both
            # uniformly.
            gates: list[_Gate] = []
            if when is not None:
                when_list = when if isinstance(when, list) else [when]
                gates = [_parse_gate(name, raw_gate) for raw_gate in when_list]

            release_list = release if isinstance(release, list) else [release]
            release_gates = [_parse_gate(name, step) for step in release_list]
            if release_gates and not gates:
                raise ValueError(f"state '{name}' needs entry conditions before release conditions")
            for step in release_gates:
                conditions = getattr(step, 'conditions', None)
                if conditions is not None and not any(c.enabled for c in conditions):
                    raise ValueError(f"state '{name}' release steps need an enabled condition")

            select_direction = select.get("direction", "strongest")
            if select_direction not in _SELECT_DIRECTIONS:
                raise ValueError(
                    f"state '{name}' has unknown select direction '{select_direction}'. "
                    f"Valid: {', '.join(sorted(_SELECT_DIRECTIONS))}"
                )
            select_method = select.get("method", "momentum")
            if select_method not in _SELECT_METHODS:
                raise ValueError(
                    f"state '{name}' has unknown select method '{select_method}'. Valid: {', '.join(sorted(_SELECT_METHODS))}"
                )
            select_count = select.get("count", 1)
            if select_count < 1:
                raise ValueError(f"state '{name}' select.count must be >= 1")
            if select_count > len(candidates):
                raise ValueError(
                    f"state '{name}' select.count ({select_count}) can't exceed its own candidates list "
                    f"({len(candidates)})"
                )
            select_window = select.get("window", 10)
            if select_window < 1:
                raise ValueError(f"state '{name}' select.window must be >= 1")

            parsed.append(
                _AllocationState(
                    name, list(candidates), gates,
                    select_direction, select_count, select_window, release_gates,
                )
            )

        self._states = parsed
        if len({s.name for s in parsed}) != len(parsed):
            raise ValueError("State names must be unique")
        self._states_by_name = {s.name: s for s in parsed}
        self._max_concurrent = max(s.select_count for s in parsed)

    @property
    def warmup_bars(self) -> int:
        periods = []
        for state in self._states:
            for gate in state.gates + state.release_gates:
                if isinstance(gate, (IndicatorRequirement, _BreadthGate)):
                    periods.append(gate.indicator_period + gate.confirm_bars_needed)
                elif isinstance(gate, _CompareGate):
                    periods.append(gate.window)
                elif isinstance(gate, _MacroGate):
                    periods.append(gate.confirm_bars_needed)
            if state.select_count > 1 or len(state.candidates) > 1:
                periods.append(state.select_window)
        return max(periods) if periods else 0

    def prepare_universe(self, universe: dict[str, BarSeries]) -> None:
        calendar = next(iter(universe.values())).closes.index
        selection = pd.Series([frozenset()] * len(calendar), index=calendar, dtype=object)
        # Which state's name won each bar -- None wherever nothing matched
        # (selection stays the empty frozenset there too, i.e. flat/cash).
        # Kept alongside `selection` purely so generate_signals can explain
        # WHY a given bar's pick is what it is (see _AllocationState.describe)
        # without re-running every state's own matches() a second time.
        matched_state = pd.Series([None] * len(calendar), index=calendar, dtype=object)

        triggers = [state.matches(universe, calendar).fillna(False).to_numpy(dtype=bool)
                    for state in self._states]
        releases = [[_gate_trigger(gate, universe, calendar).fillna(False).to_numpy(dtype=bool)
                     for gate in state.release_gates] for state in self._states]
        picks = [self._pick_candidates(state, universe, calendar) for state in self._states]
        active = [False] * len(self._states)
        progress = [0] * len(self._states)
        holding = pd.Series(False, index=calendar)
        for bar in range(len(calendar)):
            released = set()
            # Update remembered states on every bar, including when a higher state wins.
            for i in range(len(self._states)):
                if not active[i]:
                    continue
                if triggers[i][bar]:
                    progress[i] = 0  # a fresh entry trigger restarts the release sequence
                elif releases[i][progress[i]][bar]:
                    progress[i] += 1  # at most one step per bar, strictly in sequence
                    if progress[i] == len(releases[i]):
                        active[i] = False
                        progress[i] = 0
                        released.add(i)
            for i, state in enumerate(self._states):
                if i in released or not (active[i] or triggers[i][bar]):
                    continue
                holding.iloc[bar] = active[i] and not triggers[i][bar]
                if releases[i] and not active[i]:
                    active[i] = True  # only a winning state can enter its hold phase
                    progress[i] = 0
                selection.iloc[bar] = picks[i].iloc[bar]
                matched_state.iloc[bar] = state.name
                break
        self._holding_state = holding
        self._selection = selection
        self._matched_state = matched_state
        self._universe = universe

    def _pick_candidates(self, state: _AllocationState, universe: dict[str, BarSeries], calendar: pd.Index) -> pd.Series:
        if state.candidates == [CASH]:
            # No returns to rank, no BarSeries to read (CASH isn't a real
            # traded symbol) -- every bar this state wins just gets the
            # same empty selection a genuinely-unmatched bar would get.
            return pd.Series([frozenset()] * len(calendar), index=calendar, dtype=object)
        # method is always "momentum" today (the only entry in
        # _SELECT_METHODS, enforced in __post_init__): trailing
        # select_window-bar return per candidate, top/bottom select_count
        # symbols held. Generalizes ComposerHolyGrailStrategy's own
        # hedge_symbol_a/b 2-way momentum pick to N candidates and to
        # picking more than one at once.
        returns = pd.DataFrame(
            {
                sym: universe[sym].closes.pct_change(state.select_window).reindex(calendar).ffill()
                for sym in state.candidates
            }
        )
        ascending = state.select_direction == "weakest"

        def pick_row(row: pd.Series) -> frozenset:
            valid = row.dropna()
            if valid.empty:
                return frozenset()
            ordered = valid.sort_values(ascending=ascending)
            return frozenset(ordered.index[: state.select_count])

        return returns.apply(pick_row, axis=1)

    def generate_signals(self, bars: BarSeries) -> Signals:
        symbol = bars.symbol
        calendar = bars.df.index
        selection = self._selection.reindex(calendar, fill_value=frozenset())
        matched_state = self._matched_state.reindex(calendar)
        is_selected = selection.apply(lambda s: symbol in s)
        was_selected = is_selected.shift(1, fill_value=False)
        buy_trigger = is_selected & ~was_selected
        sell_trigger = ~is_selected & was_selected

        # Looked up once per trigger bar (not precomputed for every bar) --
        # matched_state.loc[t] names which state won this bar; _states_by_name
        # resolves that back to the actual _AllocationState so its own
        # describe()/pick_description() can explain WHY, with the real
        # indicator reading at t, not just a generic "buys X"/"sells X".
        def explain(t: pd.Timestamp) -> str | None:
            state = self._states_by_name.get(matched_state.loc[t])
            if state is None:
                return None
            if self._holding_state.loc[t]:
                release_text = ' → then '.join(''.join(text for text, _ in _gate_condition_parts(gate))
                                               for gate in state.release_gates)
                return f"'{state.name}' remains active; awaiting release: {release_text}"
            return f"'{state.name}' matched: {state.describe(self._universe, calendar, t)}"

        buy_reason = pd.Series(index=calendar, dtype=object)
        for t in buy_trigger[buy_trigger].index:
            reason = explain(t)
            state = self._states_by_name.get(matched_state.loc[t])
            pick_text = state.pick_description() if state is not None else ""
            buy_reason.loc[t] = (
                f"{reason} → buys {symbol}{pick_text}" if reason else f"Tactical allocation buys {symbol}"
            )

        sell_reason = pd.Series(index=calendar, dtype=object)
        for t in sell_trigger[sell_trigger].index:
            next_pick = selection.loc[t]
            reason = explain(t)
            if not next_pick:
                sell_reason.loc[t] = (f"{reason} → sells {symbol} for CASH" if reason
                                      else f"Tactical allocation sells {symbol} (no state matched -- moving to cash)")
                continue
            sell_reason.loc[t] = (
                f"{reason} → sells {symbol} for {', '.join(sorted(next_pick))}" if reason
                else f"Tactical allocation sells {symbol} for {', '.join(sorted(next_pick))}"
            )

        indicators, secondary_indicators = self._chart_gates(bars)
        return Signals(
            buy_trigger, sell_trigger, buy_reason, sell_reason,
            indicators=indicators, secondary_indicators=secondary_indicators,
        )

    def _chart_gates(self, bars: BarSeries) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
        """Indicator lines worth drawing on `bars`' own symbol's chart --
        every IndicatorRequirement gate pinned to THIS symbol (via its own
        `symbol` field -- see conditions.py's IndicatorRequirement.symbol
        docstring) plus every _MacroGate (global context, not tied to any
        one symbol, so drawn on every symbol's own chart rather than just
        one). _BreadthGate/_CompareGate are basket-level, with no single
        symbol's panel they naturally belong to -- not drawn (yet). A gate
        reused across more than one state (e.g. the same QQQ SMA(200) gating
        both an entry and an exit) collapses to one line via
        display_name-keyed dicts, same convention IndicatorThresholdStrategy
        already uses for its own buy/sell requirement overlap."""
        indicators: dict[str, pd.Series] = {}
        secondary_indicators: dict[str, pd.Series] = {}
        for state in self._states:
            for gate in state.gates + state.release_gates:
                if isinstance(gate, IndicatorRequirement):
                    if gate.symbol != bars.symbol or not gate.show_on_chart:
                        continue
                    target = secondary_indicators if gate.is_secondary else indicators
                    target.setdefault(gate.display_name, gate.chart_series(bars))
                elif isinstance(gate, _MacroGate):
                    secondary_indicators.setdefault(
                        MACRO_LABELS[gate.series], macro_series_aligned(gate.series, bars.df.index)
                    )
        return indicators, secondary_indicators

    def secondary_indicator_reference_lines(self, symbol: str) -> dict[str, list[tuple[float, str]]]:
        # Same convention as IndicatorThresholdStrategy's own override --
        # every reference line comes straight from a configured condition's
        # own threshold value, so it always matches whatever `states` says
        # even after editing the config. Only IndicatorRequirement gates
        # pinned to `symbol` have fixed threshold levels worth drawing here
        # (_MacroGate's own levels are only meaningful against ITS series'
        # own scale, e.g. margin-debt-YoY percent, not a price-scale
        # symbol's chart -- see _chart_gates for where that line itself
        # still gets drawn, just without matching reference lines here).
        lines: dict[str, list[tuple[float, str]]] = {}
        for state in self._states:
            for gate in state.gates + state.release_gates:
                if not (isinstance(gate, IndicatorRequirement) and gate.symbol == symbol and gate.show_on_chart):
                    continue
                if not gate.is_secondary:
                    continue
                entries = lines.setdefault(gate.display_name, [])
                for pair in gate.reference_lines():
                    if pair not in entries:
                        entries.append(pair)
        return lines

    def position_size_fraction(self, n: int) -> float:
        # Fixed fraction, same reasoning as ComposerHolyGrailStrategy's own
        # override (never truly 1/n equal-weight across the whole traded
        # universe) -- but divided by _max_concurrent (the largest
        # select.count across every state, >= 1) rather than always 1, since
        # a state with count > 1 holds that many candidates AT ONCE and each
        # needs its own slice of equity, not the whole fixed fraction each.
        # A state with a SMALLER count than _max_concurrent (e.g. count=1
        # when another state's count=2) under-deploys on purpose on its own
        # days -- conservative (never over-allocates) rather than precisely
        # capital-efficient every day, which would need per-bar knowledge of
        # "how many is TODAY's active state holding", not just static n.
        return (1 - self.cash_buffer_percent / 100) / self._max_concurrent
