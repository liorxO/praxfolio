from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .metrics import Metrics
from .trade import Trade
from .trade_statistics import TradeStatistics

# The special value recognized (bare, with no ":mode" suffix) inside a
# `benchmarks` list (CLI --benchmark, YAML backtest.benchmarks) to opt IN
# the same-universe Buy & Hold benchmark -- kebab-case like every other
# enum-style config value in this codebase, and lowercase specifically so
# it can never collide with a real ticker symbol (always uppercase, no
# hyphens). Not on by default -- see BenchmarkSpec/parse_benchmark_spec
# below and BacktestEngine.run's own benchmark_specs param.
BUY_AND_HOLD_BENCHMARK = "buy-and-hold"

_BENCHMARK_MODES = {"buy-and-hold", "strategy"}


@dataclass(frozen=True)
class BenchmarkSpec:
    """One parsed entry from a `benchmarks` list -- what BacktestEngine.run
    actually consumes, after parse_benchmark_spec has turned a raw string
    like "AAPL+MSFT:strategy" into structured data.

    symbols: None means "whatever the strategy itself is trading" (the
    same-universe case, written as bare BUY_AND_HOLD_BENCHMARK) -- always
    paired with mode="buy-and-hold", since "the strategy's own universe,
    run through the strategy's own rules" would just be the strategy's own
    result, not a meaningful comparison. Otherwise a tuple of one or more
    ticker symbols (a basket, equal-weighted like any other universe here).

    mode: "buy-and-hold" (the default) passively buys every symbol on day
    one and never sells -- pure exposure, no signals. "strategy" instead
    runs the SAME active strategy (its own buy/sell rules, entry_stop,
    trailing_stop, reentry_policy -- everything) against this spec's
    symbols instead of whatever it's actually trading -- "how would this
    same strategy have done on a DIFFERENT symbol/basket," not just "how
    did the symbol itself do.\""""

    symbols: tuple[str, ...] | None
    mode: str = "buy-and-hold"


def parse_benchmark_spec(raw: str) -> BenchmarkSpec:
    """Parses one `benchmarks` list entry (CLI --benchmark value or YAML
    list item). Grammar: "<SYMBOLS>[:<MODE>]", where SYMBOLS is one ticker
    (AAPL) or a '+'-joined basket (AAPL+MSFT+GOOGL), and MODE is
    "buy-and-hold" (default, may be omitted) or "strategy". Bare
    BUY_AND_HOLD_BENCHMARK ("buy-and-hold", case-insensitive) is the one
    special case: no symbols at all, meaning the strategy's own traded
    universe -- see BenchmarkSpec's own docstring for why that can only
    ever pair with mode="buy-and-hold".

    Examples: "SPY" -> SPY, buy-and-hold. "SPY:strategy" -> run the current
    strategy on SPY. "buy-and-hold" -> the strategy's own universe,
    buy-and-hold. "AAPL+MSFT:strategy" -> run the current strategy on an
    equal-weight AAPL/MSFT basket."""
    s = raw.strip()
    if s.lower() == BUY_AND_HOLD_BENCHMARK:
        return BenchmarkSpec(symbols=None, mode="buy-and-hold")
    if ":" in s:
        symbols_part, _, mode_part = s.rpartition(":")
        mode = mode_part.strip().lower()
        if mode not in _BENCHMARK_MODES:
            raise ValueError(
                f"Unknown benchmark mode '{mode_part.strip()}' in '{raw}'. "
                f"Valid modes: {', '.join(sorted(_BENCHMARK_MODES))}"
            )
        if symbols_part.strip().lower() == BUY_AND_HOLD_BENCHMARK:
            # Otherwise this would silently fall through to the general
            # parsing below and get treated as a literal (nonexistent)
            # ticker symbol -- a confusing downstream data-fetch error
            # instead of a clear one right here.
            raise ValueError(
                f"'{BUY_AND_HOLD_BENCHMARK}' can't take a mode suffix like '{raw}' -- it always means the "
                "strategy's own traded universe with mode=buy-and-hold (running the strategy against its OWN "
                "universe wouldn't be a meaningful comparison, see BenchmarkSpec's own docstring)"
            )
    else:
        symbols_part, mode = s, "buy-and-hold"
    symbols = tuple(sym.strip().upper() for sym in symbols_part.split("+") if sym.strip())
    if not symbols:
        raise ValueError(
            f"Benchmark '{raw}' needs at least one symbol, or bare '{BUY_AND_HOLD_BENCHMARK}' "
            "for the strategy's own traded universe"
        )
    return BenchmarkSpec(symbols=symbols, mode=mode)


@dataclass
class Benchmark:
    """One comparison line to judge the strategy against, using the SAME
    initial_capital as the strategy's own run (not a split/divided fraction
    of it) -- e.g. "$100,000 traded across your stock list" is compared
    against "$100,000 in SPY buy & hold," not $100,000 split between them.
    Built from a BenchmarkSpec (see parse_benchmark_spec) -- one of:

    - "<symbols>: Buy & Hold" (mode="buy-and-hold", the default): what would
      have happened if, instead of running the strategy's actual buy/sell
      rules, you had simply bought every symbol in spec.symbols on day one
      (splitting capital equally across them) and never sold, holding to
      the end of the window. No market timing, no signals -- pure passive
      exposure. Computed by running the exact same walk machinery as the
      strategy, just with BuyAndHoldStrategy() (buy on bar 1, never sell)
      in place of the real strategy. spec.symbols=None is the special case
      of this over the strategy's OWN traded universe (opted into via bare
      BUY_AND_HOLD_BENCHMARK) -- it answers "was running this strategy
      worth it, versus just buying these same stocks and doing nothing?"; a
      real spec.symbols list (one external ticker, e.g. SPY, or a custom
      multi-symbol basket) answers the more standard "did this strategy
      beat the market (or some other basket) at all?"
    - "<symbols>: <strategy name>" (mode="strategy"): the SAME active
      strategy -- its own buy/sell rules, entry_stop, trailing_stop,
      reentry_policy, everything -- run against spec.symbols INSTEAD of
      whatever it's actually trading. Answers a different question than
      buy-and-hold does: "how would this exact strategy have performed on
      a different symbol/basket," not "how did that symbol/basket do on
      its own." Needs the SAME warmup treatment as the strategy's own
      universe (unlike buy-and-hold, which needs none) since its
      indicators are real -- see cli.py's _fetch_universe.

    Every field below is standard output of BacktestEngine's own walk, so a
    Benchmark and the strategy's own result are directly comparable --
    same fields, same units, same math.
    """

    label: str  # "<symbols>: Buy & Hold" or "<symbols>: <strategy name>"

    equity: pd.Series
    # Total portfolio DOLLAR VALUE (cash + market value of any open
    # positions) at each bar -- literally "what your account balance would
    # read" over time. Starts at initial_capital (e.g. $100,000) and moves
    # as positions gain/lose value. This is the line plotted on the chart;
    # equity.iloc[-1] is the final portfolio value at the end of the run.

    returns: pd.Series
    # Bar-over-bar PERCENT CHANGE in equity (equity.pct_change()) -- e.g. if
    # equity went from $100,000 to $101,000 in one day, that day's return
    # is +1%. Needed (not just the equity curve itself) to measure
    # volatility for risk-adjusted metrics like Sharpe, which require the
    # sequence of period returns, not just the cumulative total.

    metrics: Metrics
    # Equity-curve summary stats: total_return (overall % growth),
    # cagr (Compound Annual Growth Rate -- the constant annual growth rate
    # that would produce the same total return, so backtests of different
    # lengths can be compared on equal footing), sharpe (return earned per
    # unit of volatility/risk taken -- higher means steadier gains, not
    # just bigger ones), max_drawdown (the worst peak-to-trough decline the
    # equity curve ever experienced -- "how bad did it get before
    # recovering"), and total_fees_paid (dollars spent on commissions).

    trade_statistics: TradeStatistics
    # Trade-quality summary (win rate, profit factor, etc. -- see
    # trade_statistics.py for full explanations of each field). For a
    # buy-and-hold benchmark this is usually trivial (one trade per symbol,
    # never closed), but computed the same way for consistency.

    trades: list[Trade]

    contributions: pd.Series
    # Per-bar contributed dollar amount, aligned 1:1 with `equity` (0.0 on
    # every non-contribution bar) -- see walk()'s own return value. All-
    # zero when this run had no contribution schedule configured. Needed
    # (not just Metrics.total_contributed's single summary number) by the
    # Equity chart's Candles view (see _equity_period_candles), which nets
    # a period's own contribution back out of that CANDLE's return% --
    # otherwise a benchmark's period return would jump the same way a raw
    # equity.pct_change() would on a contribution bar (see
    # compute_metrics's own docstring for the identical reasoning applied
    # to Sharpe/volatility).

    is_same_universe: bool = False
    # True for exactly the "<traded symbols>: Buy & Hold" kind described
    # above (opted into via BUY_AND_HOLD_BENCHMARK), False for every
    # external market-index one -- lets a caller (see equity.py's header
    # card) find the same-universe entry by MEANING, not by assuming it
    # sits at benchmarks[0]. It might not be present at all now that it's
    # opt-in rather than automatic, and even when present, list order is
    # never guaranteed to put it first.

    mode: str = "buy-and-hold"
    # Mirrors the BenchmarkSpec.mode this Benchmark was built from --
    # "buy-and-hold" or "strategy" (see BenchmarkSpec's own docstring).
    # Lets a caller (see equity.py's header card) pick specifically a
    # PASSIVE comparison (mode="buy-and-hold") when choosing which
    # benchmark to headline, without parsing that back out of `label`'s
    # own free-text "<symbols>: Buy & Hold"/"<symbols>: <strategy name>"
    # suffix.
