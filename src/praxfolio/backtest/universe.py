from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

import pandas as pd

from praxfolio.data import DataSourceError, YahooDataSource
from praxfolio.models import BarSeries, DataRequest, Resolution, SymbolInfo


def fetch_universe(
    symbols: list[str],
    start: datetime,
    end: datetime,
    res: Resolution,
    benchmark_symbols: list[str],
    warmup_bars: int,
    source: YahooDataSource,
    strategy_mode_benchmark_symbols: set[str] = frozenset(),
    on_status: Callable[[str], None] | None = None,
) -> tuple[dict[str, BarSeries], dict[str, BarSeries], dict[str, SymbolInfo], pd.Timestamp, pd.Timestamp]:
    """Fetches the traded universe + any external benchmark symbols, trims
    every one of them to their shared common date range, and extends the
    traded universe backward with `warmup_bars` of extra history so
    rolling-window indicators/trailing stops have real values from day 1 of
    that common range. Originally cli.py's own `_fetch_universe` -- pulled
    out here so both the CLI and the web UI's synchronous backtest-run route
    share one fetch/trim/warmup implementation instead of two that could
    drift apart.

    Unlike the CLI's original version, this RAISES (DataSourceError,
    ValueError) directly on a real fetch failure or an empty overlapping
    range, rather than printing to the console and exiting the process --
    what "failure" means is a caller decision (CLI: print red text and
    exit; web: render a failed run row), not this function's. `on_status`,
    if given, receives human-readable progress strings (fetch progress,
    warmup warnings, an effective-start-date note) -- purely informational,
    never a substitute for exception handling.

    strategy_mode_benchmark_symbols: which of `benchmark_symbols` are used
    in a mode="strategy" BenchmarkSpec and so ALSO need the same warmup
    extension as the traded universe -- a plain buy-and-hold benchmark needs
    none.

    Returns (universe, benchmark_bars, symbol_info, common_start, common_end).
    """

    def status(message: str) -> None:
        if on_status is not None:
            on_status(message)

    universe: dict[str, BarSeries] = {}
    for symbol in symbols:
        status(f"Fetching {symbol}...")
        request = DataRequest(symbol=symbol, start=start, end=end, resolution=res)
        bars = source.get_bars(request)
        universe[bars.symbol] = bars

    symbol_info: dict[str, SymbolInfo] = {}
    for symbol in universe:
        status(f"Looking up {symbol}...")
        symbol_info[symbol] = source.get_symbol_info(symbol)

    benchmark_bars: dict[str, BarSeries] = {}
    for symbol in benchmark_symbols:
        if symbol.strip().upper() in universe:
            continue  # already part of the traded universe
        status(f"Fetching benchmark {symbol}...")
        request = DataRequest(symbol=symbol, start=start, end=end, resolution=res)
        bars = source.get_bars(request)
        benchmark_bars[bars.symbol] = bars

    # Symbols can each have different actual history available -- yfinance
    # silently returns whatever range it has rather than erroring on an
    # earlier request, so without this a benchmark with more history gets
    # extra years of compounding the traded universe never had to compete
    # over, skewing CAGR/total-return comparisons. Trim every fetched symbol
    # (traded and benchmark alike) to their latest common start / earliest
    # common end.
    all_bars = {**universe, **benchmark_bars}
    starts = [bars.start for bars in all_bars.values()]
    common_start = max(starts)
    common_end = min(bars.end for bars in all_bars.values())
    if common_start > common_end:
        raise ValueError("Requested symbols and benchmarks share no overlapping date range")
    if common_start > min(starts):
        status(
            f"Note: effective start moved to {common_start:%Y-%m-%d} "
            "(latest date every symbol/benchmark has data from, for a fair comparison)"
        )
    for symbol, bars in all_bars.items():
        trimmed = bars.df.loc[common_start:common_end]
        if trimmed.empty:
            raise ValueError(
                f"{symbol} has no bars in the common range {common_start:%Y-%m-%d} to {common_end:%Y-%m-%d}"
            )
        all_bars[symbol] = BarSeries(symbol=bars.symbol, resolution=bars.resolution, df=trimmed)
    universe = {s: all_bars[s] for s in universe}
    benchmark_bars = {s: all_bars[s] for s in benchmark_bars}

    for bars in universe.values():
        status(
            f"{bars.symbol}: {len(bars)} bars ({bars.start:%Y-%m-%d} to "
            f"{bars.end:%Y-%m-%d}), last close {bars.raw_closes.iloc[-1]:.2f}"
        )

    # Fetches extra history before common_start purely so the strategy's own
    # rolling-window indicators have a real value from day 1 of the
    # displayed range -- see Strategy.warmup_bars. A failure here is
    # non-fatal (warm-up is an enhancement, not a hard requirement), so it's
    # skipped with a warning rather than failing the whole fetch, regardless
    # of caller.
    if warmup_bars > 0:
        warmup_start = common_start - timedelta(days=res.warmup_calendar_days(warmup_bars))
        symbols_needing_warmup = list(universe) + [
            s for s in benchmark_bars if s in strategy_mode_benchmark_symbols
        ]
        for symbol in symbols_needing_warmup:
            try:
                request = DataRequest(symbol=symbol, start=warmup_start, end=common_start, resolution=res)
                status(f"Fetching warm-up history for {symbol}...")
                warmup_fetch = source.get_bars(request)
            except (DataSourceError, ValueError) as exc:
                status(f"Warning: couldn't fetch warm-up history for {symbol}: {exc}")
                continue
            warmup_only = warmup_fetch.df[warmup_fetch.df.index < common_start]
            if warmup_only.empty:
                continue
            target = universe if symbol in universe else benchmark_bars
            extended_df = pd.concat([warmup_only, target[symbol].df])
            target[symbol] = BarSeries(symbol=symbol, resolution=target[symbol].resolution, df=extended_df)

    return universe, benchmark_bars, symbol_info, common_start, common_end
