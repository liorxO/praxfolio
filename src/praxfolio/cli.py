from __future__ import annotations

from datetime import datetime, timedelta
from itertools import product
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich.console import Console

from praxfolio.backtest import (
    OBJECTIVES,
    AlwaysReentryPolicy,
    BacktestEngine,
    BenchmarkSpec,
    ChandelierTrailingStop,
    FillTiming,
    GainCaptureTrailingStop,
    MilestoneGainCaptureTrailingStop,
    PercentTrailingStop,
    StopLossCooldownReentryPolicy,
    StopLossFreshConfirmationReentryPolicy,
    StopLossRecoveryReentryPolicy,
    SweepResult,
    TrailingStopCooldownReentryPolicy,
    TrailingStopFreshConfirmationReentryPolicy,
    TrailingStopRecoveryReentryPolicy,
    calmar_ratio,
    load_config,
    parse_benchmark_spec,
    parse_sweep_float,
    parse_sweep_int,
    resolve_commission,
    resolve_entry_stop,
    resolve_reentry_policy,
    resolve_trailing_stop,
    sort_key,
    write_csv,
)
from praxfolio.charts import EquityChart, IndicatorTrace, PriceChart, render_optimize_report
from praxfolio.data import DataSourceError, YahooDataSource
from praxfolio.indicators import bollinger_bands
from praxfolio.indicators import sma as compute_sma
from praxfolio.models import BarSeries, Basis, DataRequest, Resolution, SymbolInfo
from praxfolio.strategies import ComposerHolyGrailStrategy, SMAThresholdStrategy, resolve_strategy

app = typer.Typer(
    help="PraxFolio — market data and strategy backtesting toolkit.",
    no_args_is_help=True,
)
# Data fetches (Yahoo Finance over the network) and the walk itself can take
# a few seconds with zero terminal output otherwise -- a spinner gives
# immediate feedback that something is happening rather than an apparent hang.
console = Console()


@app.callback()
def main() -> None:
    """PraxFolio — market data and strategy backtesting toolkit."""
    # Forces Typer to keep subcommand mode ("pf show ...") even while
    # there is only one command, so the CLI shape is stable as commands
    # like "run" and "compare" are added.


@app.command()
def show(
    symbols: list[str] = typer.Argument(..., help="Ticker symbol(s), e.g. AAPL MSFT"),
    start: datetime = typer.Option(..., "--start", "-s", help="Start date (YYYY-MM-DD)"),
    end: Optional[datetime] = typer.Option(
        None, "--end", "-e", help="End date (YYYY-MM-DD), defaults to now"
    ),
    resolution: str = typer.Option(
        Resolution.D1.value,
        "--resolution",
        "-r",
        help="Bar resolution: " + ", ".join(r.value for r in Resolution),
    ),
    out: Path = typer.Option(
        Path("charts"), "--out", "-o", help="Directory for the HTML chart"
    ),
    no_open: bool = typer.Option(
        False, "--no-open", help="Don't open the chart in a browser"
    ),
    sma: list[int] = typer.Option(
        [], "--sma", help="Overlay SMA line(s), e.g. --sma 20 --sma 50"
    ),
    bbands: list[int] = typer.Option(
        [], "--bbands", help="Overlay Bollinger Bands (2 std dev), e.g. --bbands 20"
    ),
    volume: bool = typer.Option(
        False, "--volume", help="Show a volume subplot below the price (single symbol only)"
    ),
    basis: str = typer.Option(
        Basis.PRICE.value,
        "--basis",
        "-b",
        help="Comparison basis for multi-symbol charts: " + ", ".join(b.value for b in Basis),
    ),
) -> None:
    """Fetch prices for one or more tickers and render an interactive chart.

    One symbol gives a candlestick chart (use --volume to add a volume
    subplot); several symbols give a comparison overlay, controlled by
    --basis (raw price by default).
    """
    try:
        res = Resolution.parse(resolution)
    except ValueError as exc:
        _fail(str(exc))

    try:
        comparison_basis = Basis.parse(basis)
    except ValueError as exc:
        _fail(str(exc))

    end = end or datetime.now()
    source = YahooDataSource()
    series: list[BarSeries] = []
    for symbol in symbols:
        try:
            request = DataRequest(symbol=symbol, start=start, end=end, resolution=res)
            with console.status(f"Fetching {symbol}..."):
                bars = source.get_bars(request)
        except (DataSourceError, ValueError) as exc:
            _fail(str(exc))
        series.append(bars)
        typer.echo(
            f"{bars.symbol}: {len(bars)} bars ({bars.start:%Y-%m-%d} to "
            f"{bars.end:%Y-%m-%d}), last close {bars.raw_closes.iloc[-1]:.2f}"
        )

    if comparison_basis is not Basis.PRICE and len(series) == 1:
        _fail(
            "--basis requires multiple symbols "
            "(single-symbol chart shows a candlestick, not a comparison line)"
        )

    indicators: list[IndicatorTrace] = []
    if sma or bbands:
        if len(series) > 1:
            _fail("Indicators require a single symbol")
        closes = series[0].closes
        for window in sma:
            group = f"sma{window}"
            indicators.append(
                IndicatorTrace(f"SMA({window})", compute_sma(closes, window), group=group)
            )
        for window in bbands:
            bands = bollinger_bands(closes, window)
            group = f"bbands{window}"
            indicators.append(
                IndicatorTrace(
                    f"BB({window}) upper", bands.upper, group=group, dash="dot", show_in_legend=False
                )
            )
            indicators.append(IndicatorTrace(f"BB({window})", bands.middle, group=group))
            indicators.append(
                IndicatorTrace(
                    f"BB({window}) lower", bands.lower, group=group, dash="dot", show_in_legend=False
                )
            )

    name = _symbols_tag([b.symbol for b in series])
    date_range = f"{series[0].start:%Y-%m-%d}_{series[0].end:%Y-%m-%d}"
    filename = f"{name}_{res.value}_{date_range}"
    tags = list(dict.fromkeys(trace.group for trace in indicators))
    if volume:
        tags.append("volume")
    if comparison_basis is not Basis.PRICE:
        tags.append(comparison_basis.value)
    if tags:
        filename += "_" + "-".join(tags)
    path = out / f"{filename}.html"
    PriceChart(
        series, indicators=indicators, show_volume=volume, basis=comparison_basis
    ).to_html(path, open_browser=not no_open)
    typer.secho(f"Chart written to {path}", fg=typer.colors.GREEN)


def _resolve_benchmarks(raw_specs: list[str]) -> tuple[list[BenchmarkSpec], list[str], set[str]]:
    """Parses --benchmark/backtest.benchmarks strings (see
    parse_benchmark_spec's own grammar) into BenchmarkSpecs. Returns
    (the parsed specs; the union of every real ticker symbol referenced
    across all of them, to fetch via _fetch_universe; the subset of those
    specifically needing warmup -- symbols used in a mode="strategy" spec,
    since those run the real strategy's own indicators, unlike a plain
    buy-and-hold which needs none)."""
    specs: list[BenchmarkSpec] = []
    for raw in raw_specs:
        try:
            specs.append(parse_benchmark_spec(raw))
        except ValueError as exc:
            _fail(str(exc))
    external_symbols = sorted({sym for spec in specs for sym in (spec.symbols or ())})
    warmup_symbols = {sym for spec in specs if spec.mode == "strategy" for sym in (spec.symbols or ())}
    return specs, external_symbols, warmup_symbols


def _fetch_universe(
    symbols: list[str],
    start: datetime,
    end: datetime,
    res: Resolution,
    benchmark_symbols: list[str],
    warmup_bars: int,
    source: YahooDataSource,
    strategy_mode_benchmark_symbols: set[str] = frozenset(),
) -> tuple[dict[str, BarSeries], dict[str, BarSeries], dict[str, SymbolInfo], pd.Timestamp, pd.Timestamp]:
    """Fetches the traded universe + any external benchmark symbols, trims
    every one of them to their shared common date range, and extends the
    traded universe backward with `warmup_bars` of extra history so
    rolling-window indicators/trailing stops have real values from day 1 of
    that common range. Shared by `backtest` and `optimize` -- both need the
    exact same fetch/trim/warmup semantics, just with `warmup_bars` computed
    differently (a single strategy's own requirement vs. the max across an
    entire parameter grid -- see optimize's own call site).

    strategy_mode_benchmark_symbols: which of `benchmark_symbols` are used
    in a mode="strategy" BenchmarkSpec (see _resolve_benchmarks) and so ALSO
    need the same warmup extension as the traded universe -- a plain
    buy-and-hold benchmark needs none (see the original reasoning below),
    but running the real strategy against a benchmark symbol needs its
    indicators valid from day 1 too, same as the strategy's own universe.

    Returns (universe, benchmark_bars, symbol_info, common_start, common_end).
    """
    universe: dict[str, BarSeries] = {}
    for symbol in symbols:
        try:
            request = DataRequest(symbol=symbol, start=start, end=end, resolution=res)
            with console.status(f"Fetching {symbol}..."):
                bars = source.get_bars(request)
        except (DataSourceError, ValueError) as exc:
            _fail(str(exc))
        universe[bars.symbol] = bars

    symbol_info: dict[str, SymbolInfo] = {}
    for symbol in universe:
        with console.status(f"Looking up {symbol}..."):
            symbol_info[symbol] = source.get_symbol_info(symbol)

    benchmark_bars: dict[str, BarSeries] = {}
    for symbol in benchmark_symbols:
        if symbol.strip().upper() in universe:
            continue  # already part of the traded universe
        try:
            request = DataRequest(symbol=symbol, start=start, end=end, resolution=res)
            with console.status(f"Fetching benchmark {symbol}..."):
                bars = source.get_bars(request)
        except (DataSourceError, ValueError) as exc:
            _fail(str(exc))
        benchmark_bars[bars.symbol] = bars

    # Symbols can each have different actual history available (e.g. QQQ only
    # goes back to 1999 while SPY goes back to 1990) -- yfinance silently
    # returns whatever range it has rather than erroring on an earlier
    # request, so without this a benchmark with more history gets extra years
    # of compounding the traded universe never had to compete over, skewing
    # CAGR/total-return comparisons. Trim every fetched symbol (traded and
    # benchmark alike) to their latest common start / earliest common end.
    all_bars = {**universe, **benchmark_bars}
    starts = [bars.start for bars in all_bars.values()]
    common_start = max(starts)
    common_end = min(bars.end for bars in all_bars.values())
    if common_start > common_end:
        _fail("Requested symbols and benchmarks share no overlapping date range")
    # Compare symbols against each other, not against the raw requested date --
    # the earliest *trading day* on/after a requested date almost never equals
    # that date exactly (weekends, holidays), which isn't a real misalignment
    # and shouldn't be reported as one. Only worth a note when some symbol's
    # own history genuinely starts later than another's.
    if common_start > min(starts):
        typer.secho(
            f"Note: effective start moved to {common_start:%Y-%m-%d} "
            "(latest date every symbol/benchmark has data from, for a fair comparison)",
            fg=typer.colors.YELLOW,
        )
    for symbol, bars in all_bars.items():
        trimmed = bars.df.loc[common_start:common_end]
        if trimmed.empty:
            _fail(f"{symbol} has no bars in the common range {common_start:%Y-%m-%d} to {common_end:%Y-%m-%d}")
        all_bars[symbol] = BarSeries(symbol=bars.symbol, resolution=bars.resolution, df=trimmed)
    universe = {s: all_bars[s] for s in universe}
    benchmark_bars = {s: all_bars[s] for s in benchmark_bars}

    for bars in universe.values():
        typer.echo(
            f"{bars.symbol}: {len(bars)} bars ({bars.start:%Y-%m-%d} to "
            f"{bars.end:%Y-%m-%d}), last close {bars.raw_closes.iloc[-1]:.2f}"
        )

    # Fetches extra history before common_start purely so the strategy's own
    # rolling-window indicators (e.g. an SMA) have a real value from day 1 of
    # the displayed range, instead of needing `window` days to elapse first
    # -- see Strategy.warmup_bars. The traded universe always needs this;
    # a benchmark symbol only needs it too if it's used in a mode="strategy"
    # BenchmarkSpec (running the real strategy, not just buy-and-hold, which
    # needs none -- see strategy_mode_benchmark_symbols). A failure here is
    # non-fatal since warm-up is an enhancement, not a hard requirement, so
    # it's skipped with a warning rather than failing the whole command.
    if warmup_bars > 0:
        warmup_start = common_start - timedelta(days=res.warmup_calendar_days(warmup_bars))
        symbols_needing_warmup = list(universe) + [
            s for s in benchmark_bars if s in strategy_mode_benchmark_symbols
        ]
        for symbol in symbols_needing_warmup:
            try:
                request = DataRequest(symbol=symbol, start=warmup_start, end=common_start, resolution=res)
                with console.status(f"Fetching warm-up history for {symbol}..."):
                    warmup_fetch = source.get_bars(request)
            except (DataSourceError, ValueError) as exc:
                typer.secho(f"Warning: couldn't fetch warm-up history for {symbol}: {exc}", fg=typer.colors.YELLOW)
                continue
            warmup_only = warmup_fetch.df[warmup_fetch.df.index < common_start]
            if warmup_only.empty:
                continue
            target = universe if symbol in universe else benchmark_bars
            extended_df = pd.concat([warmup_only, target[symbol].df])
            target[symbol] = BarSeries(symbol=symbol, resolution=target[symbol].resolution, df=extended_df)

    return universe, benchmark_bars, symbol_info, common_start, common_end


@app.command()
def backtest(
    strategy_name: Optional[str] = typer.Argument(
        None, help="Strategy to run, e.g. sma-threshold (omit when using --config)"
    ),
    symbols: Optional[list[str]] = typer.Argument(
        None, help="Ticker symbol(s) to backtest, e.g. AAPL MSFT (omit when using --config)"
    ),
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", help="TOML file fully specifying the backtest; mutually exclusive "
        "with the flag-mode arguments/options below"
    ),
    start: Optional[datetime] = typer.Option(None, "--start", "-s", help="Start date (YYYY-MM-DD)"),
    end: Optional[datetime] = typer.Option(
        None, "--end", "-e", help="End date (YYYY-MM-DD), defaults to now"
    ),
    resolution: str = typer.Option(
        Resolution.D1.value,
        "--resolution",
        "-r",
        help="Bar resolution: " + ", ".join(r.value for r in Resolution),
    ),
    window: int = typer.Option(20, "--window", "-w", help="SMA window (bars) the threshold rules use"),
    buy_confirm_days: int = typer.Option(
        3, "--buy-confirm-days", help="Consecutive days close must clear the buy threshold before a buy fires"
    ),
    sell_confirm_days: int = typer.Option(
        3, "--sell-confirm-days", help="Consecutive days close must clear the sell threshold before a sell fires"
    ),
    buy_threshold_percent: float = typer.Option(
        2.0, "--buy-threshold-percent", help="Buy level as percent above the SMA"
    ),
    sell_threshold_percent: float = typer.Option(
        2.0, "--sell-threshold-percent", help="Sell level as percent below the SMA"
    ),
    positive_slope_window: Optional[int] = typer.Option(
        None, "--positive-slope-window",
        help="Only buy when the SMA's slope has been non-decreasing (>=0, flat allowed) on every one of the "
        "last N bar-over-bar steps (one down day anywhere in the window blocks the buy); omit to disable "
        "(gates entries only, never exits)",
    ),
    stop_loss_percent: Optional[float] = typer.Option(
        None, "--stop-loss-percent", "--initial-stop-loss-percent",
        help="Hard exit if close falls this percent below the entry price; fires immediately, no confirm-days. "
        "Also usable as the initial floor before a milestone-gain trailing stop's first milestone -- see "
        "--trailing-stop-mode milestone-gain -- hence the second name, same option either way",
    ),
    early_profit_guard_min_gain_percent: Optional[float] = typer.Option(
        None, "--early-profit-guard-min-gain-percent",
        help="Only with --stop-loss-percent: once peak gain since entry reaches this percent, raises the entry "
        "stop from its original below-entry level up to "
        "--early-profit-guard-stop-above-entry-percent above entry -- locking in some gain before a "
        "milestone-gain trailing stop's own first milestone (which can require a much bigger move) ever gets "
        "a chance to. Requires --early-profit-guard-stop-above-entry-percent too",
    ),
    early_profit_guard_stop_above_entry_percent: Optional[float] = typer.Option(
        None, "--early-profit-guard-stop-above-entry-percent",
        help="Only with --early-profit-guard-min-gain-percent: where the raised stop lands, as a percent above "
        "entry. Must be less than --early-profit-guard-min-gain-percent (the trade must have already gained "
        "more than what's being locked in)",
    ),
    trailing_stop_mode: Optional[str] = typer.Option(
        None, "--trailing-stop-mode",
        help="Trailing stop type: percent, atr, gain-capture, or milestone-gain; omit to disable",
    ),
    trailing_stop_percent: Optional[float] = typer.Option(
        None, "--trailing-stop-percent",
        help="Trailing distance as percent below the highest close since entry; only for --trailing-stop-mode percent",
    ),
    trailing_stop_atr_period: int = typer.Option(
        22, "--trailing-stop-atr-period",
        help="Lookback (bars) for the Chandelier stop's highest-high and ATR; only for --trailing-stop-mode atr",
    ),
    trailing_stop_atr_multiplier: float = typer.Option(
        3.0, "--trailing-stop-atr-multiplier",
        help="ATR multiplier subtracted from the highest high; only for --trailing-stop-mode atr",
    ),
    trailing_stop_price_rise_percent: Optional[float] = typer.Option(
        None, "--trailing-stop-price-rise-percent",
        help="The price rise percent (since entry) this rule continuously reacts to; only for "
        "--trailing-stop-mode gain-capture (see --trailing-stop-milestone-size-percent for milestone-gain's "
        "own, deliberately separate equivalent)",
    ),
    trailing_stop_stop_rise_percent: Optional[float] = typer.Option(
        None, "--trailing-stop-stop-rise-percent",
        help="The percent the stop continuously rises for that same price rise (must be less than "
        "--trailing-stop-price-rise-percent); only for --trailing-stop-mode gain-capture (see "
        "--trailing-stop-stop-above-prev-milestone-percent for milestone-gain's own, deliberately separate "
        "equivalent)",
    ),
    trailing_stop_milestone_size_percent: Optional[float] = typer.Option(
        None, "--trailing-stop-milestone-size-percent",
        help="Only for --trailing-stop-mode milestone-gain: the gain% spacing between milestones -- e.g. 10 "
        "means a new milestone every 10% of peak gain since entry",
    ),
    trailing_stop_stop_above_prev_milestone_percent: Optional[float] = typer.Option(
        None, "--trailing-stop-stop-above-prev-milestone-percent",
        help="Only for --trailing-stop-mode milestone-gain: the percent above the PREVIOUS milestone's price "
        "the stop jumps to at each new milestone (must be less than "
        "--trailing-stop-milestone-size-percent). E.g. with milestone-size-percent=10/"
        "stop-above-prev-milestone-percent=2: milestone 1 at +10% gain sets the stop to entry x 1.02; "
        "milestone 2 at +20% gain sets it to (entry x 1.10) x 1.02",
    ),
    reentry_policy_name: str = typer.Option(
        "always", "--reentry-policy",
        help="Re-entry restriction after an exit: always, stop-loss-cooldown, trailing-stop-cooldown, "
        "stop-loss-fresh-confirmation, trailing-stop-fresh-confirmation, stop-loss-recovery, "
        "trailing-stop-recovery",
    ),
    reentry_cooldown_bars: Optional[int] = typer.Option(
        None, "--reentry-cooldown-bars",
        help="Bars to block re-entry after the matching exit; only for --reentry-policy "
        "stop-loss-cooldown/trailing-stop-cooldown",
    ),
    reentry_buffer_percent: Optional[float] = typer.Option(
        None, "--reentry-buffer-percent",
        help="Blocks re-entry until price closes this percent above a recovery baseline; only for "
        "--reentry-policy stop-loss-recovery (baseline = the original entry price) or "
        "trailing-stop-recovery (baseline = the trailing-stop level that fired)",
    ),
    reentry_recovery_milestones_back: int = typer.Option(
        0, "--reentry-recovery-milestones-back",
        help="Only for --reentry-policy trailing-stop-recovery: how many milestone-gain-trailing-stop "
        "milestones to walk back from the peak reached before using that milestone's own stop level as the "
        "recovery baseline, instead of the exact level that fired (0, the default) -- e.g. 2 on a trade that "
        "ratcheted up to milestone 5 uses milestone 3's level instead",
    ),
    fill_timing: str = typer.Option(
        "close", "--fill-timing",
        help="close (fills at the confirming bar's close) or next_open (fills at the next bar's open)",
    ),
    allow_fractional_shares: bool = typer.Option(
        False, "--allow-fractional-shares",
        help="Allow entries to buy a fractional share count; off by default (whole shares only, like a real "
        "brokerage market order)",
    ),
    capital: float = typer.Option(
        100_000.0, "--capital",
        help="Starting portfolio cash, allocated 1/N of current equity (N = number of symbols) at each entry",
    ),
    cash_yield_percent: Optional[float] = typer.Option(
        None, "--cash-yield-percent",
        help="Annualized yield (e.g. 4.0 for 4%/year) that idle/uninvested cash compounds at between bars -- "
        "modeling a real brokerage cash-sweep/money-market yield instead of idle cash earning nothing. "
        "Omit to disable (idle cash earns nothing, the default). Applied to the strategy AND every "
        "Buy & Hold benchmark alike.",
    ),
    contribution_amount: Optional[float] = typer.Option(
        None, "--contribution-amount",
        help="Add this many dollars to cash on a periodic schedule (see --contribution-frequency), modeling a "
        "real DCA deposit -- the strategy invests it same as any other cash. Omit to disable (a single lump-sum "
        "--capital and nothing more, the default). Applied to the strategy AND every Buy & Hold benchmark alike.",
    ),
    contribution_frequency: str = typer.Option(
        "monthly", "--contribution-frequency",
        help="How often --contribution-amount is added: daily, weekly, monthly, or yearly. Only matters if "
        "--contribution-amount is set",
    ),
    commission: str = typer.Option(
        "alpaca", "--commission",
        help="Commission schedule: alpaca, ibkr-fixed, ibkr-tiered, zero, per-share, percentage",
    ),
    commission_rate: Optional[float] = typer.Option(
        None, "--commission-rate",
        help="Only for --commission per-share ($/share) or percentage (percent of trade notional)",
    ),
    commission_min: float = typer.Option(
        0.0, "--commission-min", help="Minimum $ commission per trade, only for --commission per-share/percentage"
    ),
    commission_max_percent_of_trade: Optional[float] = typer.Option(
        None, "--commission-max-percent-of-trade",
        help="Cap commission at this percent of trade notional, only for --commission per-share",
    ),
    no_regulatory_fees: bool = typer.Option(
        False, "--no-regulatory-fees",
        help="Disable SEC/FINRA regulatory sell fees (on by default, layered on top of the chosen commission)",
    ),
    benchmark: list[str] = typer.Option(
        ["SPY"], "--benchmark",
        help="Benchmark(s) to compare against, repeatable. Grammar: SYMBOLS[:MODE] -- SYMBOLS is one ticker "
        "(SPY), a '+'-joined basket (AAPL+MSFT+GOOGL), or bare 'buy-and-hold' for the strategy's own traded "
        "universe; MODE is 'buy-and-hold' (default, may be omitted) or 'strategy' to run the CURRENT "
        "strategy's own rules against SYMBOLS instead of just holding it, e.g. SPY:strategy",
    ),
    no_benchmark: bool = typer.Option(
        False, "--no-benchmark", help="Skip every benchmark, external symbols and/or buy-and-hold alike",
    ),
    out: Path = typer.Option(
        Path("charts"), "--out", "-o", help="Directory for the HTML chart"
    ),
    no_open: bool = typer.Option(
        False, "--no-open", help="Don't open the chart in a browser"
    ),
) -> None:
    """Backtest a strategy over one or more tickers, equal-weighted across
    whichever symbols are active at each bar, compared against buy & hold
    of the same universe and (by default) a market-index benchmark.

    Flag mode:   pf backtest sma-threshold AAPL MSFT --start 2024-01-01 [options]
    Config mode: pf backtest --config strategy.toml
    """
    if config is not None and strategy_name is not None:
        _fail("Provide either a strategy name (flag mode) or --config, not both")
    if config is None and strategy_name is None:
        _fail("Provide a strategy name and symbols, or use --config")

    if config is not None:
        try:
            cfg = load_config(config)
        except (ValueError, KeyError, OSError) as exc:
            _fail(f"Failed to load config: {exc}")
        strategy = cfg.strategy
        resolved_strategy_name = cfg.strategy_name
        resolved_symbols = cfg.symbols
        resolved_start = cfg.start
        resolved_end = cfg.end
        res = cfg.resolution
        resolved_capital = cfg.capital
        resolved_fill_timing = cfg.fill_timing
        resolved_allow_fractional_shares = cfg.allow_fractional_shares
        benchmark_symbols = cfg.benchmark_symbols
        resolved_commission = cfg.commission
        commission_description = cfg.commission_description
        resolved_include_regulatory_fees = cfg.include_regulatory_fees
        resolved_cash_yield_percent = cfg.cash_yield_percent
        resolved_contribution_amount = cfg.contribution_amount
        resolved_contribution_frequency = cfg.contribution_frequency
        resolved_description = cfg.description
        # trailing_stop/reentry_policy still aren't plumbed into config mode
        # (no [trailing_stop]/[reentry_policy] table read anywhere above) --
        # flag-mode only for those two, for now.
    else:
        if start is None:
            _fail("--start is required in flag mode")
        try:
            res = Resolution.parse(resolution)
        except ValueError as exc:
            _fail(str(exc))
        try:
            strategy_cls = resolve_strategy(strategy_name)
        except ValueError as exc:
            _fail(str(exc))
        # A strategy can declare its own fixed tradable universe (e.g.
        # ComposerHolyGrailStrategy's 6-ETF rotation) instead of requiring
        # explicit symbol arguments -- only strategies with no such default
        # still require the user to supply symbols themselves.
        if not symbols:
            if strategy_cls.fixed_universe is None:
                _fail("At least one symbol is required")
            symbols = strategy_cls.fixed_universe
        try:
            resolved_trailing_stop = resolve_trailing_stop(
                trailing_stop_mode,
                trailing_stop_percent,
                trailing_stop_atr_period,
                trailing_stop_atr_multiplier,
                trailing_stop_price_rise_percent,
                trailing_stop_stop_rise_percent,
                trailing_stop_milestone_size_percent,
                trailing_stop_stop_above_prev_milestone_percent,
            )
            # --stop-loss-percent takes a positive magnitude (unchanged CLI
            # convention) -- flipped to the signed offset EntryStop.percent
            # actually stores (see entry_stop.py).
            resolved_entry_stop = resolve_entry_stop(
                -stop_loss_percent if stop_loss_percent is not None else None,
                early_profit_guard_min_gain_percent,
                early_profit_guard_stop_above_entry_percent,
            )
            resolved_reentry_policy = resolve_reentry_policy(
                reentry_policy_name, reentry_cooldown_bars, reentry_buffer_percent, reentry_recovery_milestones_back
            )
            # This CLI currently only wires up SMAThresholdStrategy's and
            # ComposerHolyGrailStrategy's own params -- a third registered
            # strategy with a different param set would need its own branch
            # here too, rather than blind **kwargs.
            if strategy_cls is SMAThresholdStrategy:
                strategy = SMAThresholdStrategy(
                    window=window,
                    buy_confirm_days=buy_confirm_days,
                    sell_confirm_days=sell_confirm_days,
                    buy_threshold_percent=buy_threshold_percent,
                    sell_threshold_percent=sell_threshold_percent,
                    positive_slope_window=positive_slope_window,
                    entry_stop=resolved_entry_stop,
                    trailing_stop=resolved_trailing_stop,
                    reentry_policy=resolved_reentry_policy,
                )
            elif strategy_cls is ComposerHolyGrailStrategy:
                strategy = ComposerHolyGrailStrategy(
                    entry_stop=resolved_entry_stop,
                    trailing_stop=resolved_trailing_stop,
                    reentry_policy=resolved_reentry_policy,
                )
            else:
                _fail(f"Strategy '{strategy_name}' has no flag-mode wiring yet")
        except (ValueError, TypeError) as exc:
            _fail(str(exc))
        try:
            resolved_commission = resolve_commission(
                commission, commission_rate, commission_min, commission_max_percent_of_trade
            )
        except ValueError as exc:
            _fail(str(exc))
        try:
            resolved_fill_timing = FillTiming(fill_timing)
        except ValueError:
            _fail(f"Unknown --fill-timing '{fill_timing}'. Valid options: close, next_open")

        resolved_strategy_name = strategy_name
        resolved_symbols = symbols
        resolved_start = start
        resolved_end = end
        resolved_capital = capital
        resolved_allow_fractional_shares = allow_fractional_shares
        commission_description = commission
        resolved_include_regulatory_fees = not no_regulatory_fees
        resolved_cash_yield_percent = cash_yield_percent
        resolved_contribution_amount = contribution_amount
        resolved_contribution_frequency = contribution_frequency if contribution_amount else None
        benchmark_symbols = [] if no_benchmark else benchmark
        # No CLI flag for a report description in flag mode -- --config is
        # the only way to set one today (see BacktestConfig.description).
        resolved_description = None

    resolved_end = resolved_end or datetime.now()
    source = YahooDataSource()
    warmup_bars = max(
        strategy.warmup_bars,
        strategy.trailing_stop.warmup_bars if strategy.trailing_stop is not None else 0,
    )
    benchmark_specs, external_benchmark_symbols, strategy_mode_benchmark_symbols = _resolve_benchmarks(
        benchmark_symbols
    )
    universe, benchmark_bars, symbol_info, common_start, common_end = _fetch_universe(
        resolved_symbols, resolved_start, resolved_end, res, external_benchmark_symbols, warmup_bars, source,
        strategy_mode_benchmark_symbols,
    )

    engine = BacktestEngine(
        strategy,
        resolved_strategy_name,
        resolved_commission,
        commission_description,
        include_regulatory_fees=resolved_include_regulatory_fees,
        fill_timing=resolved_fill_timing,
        allow_fractional_shares=resolved_allow_fractional_shares,
        cash_yield_percent=resolved_cash_yield_percent,
        contribution_amount=resolved_contribution_amount,
        contribution_frequency=resolved_contribution_frequency,
    )
    with console.status("Running backtest..."):
        result = engine.run(
            universe, initial_capital=resolved_capital, benchmark_bars=benchmark_bars, display_start=common_start,
            benchmark_specs=benchmark_specs,
        )

    sm, ss = result.strategy_metrics, result.strategy_trade_statistics
    # "contributed $X" only when configured -- keeps the summary line
    # unchanged for every run that doesn't use this feature.
    contrib_suffix = (
        f"  contributed ${sm.total_contributed - result.initial_capital:,.2f}"
        if resolved_contribution_amount
        else ""
    )
    typer.echo(
        f"Strategy:  total return {sm.total_return:+.2%}  CAGR {sm.cagr:+.2%}  "
        f"Sharpe {sm.sharpe:.2f}  volatility {sm.volatility:.2%}  max DD {sm.max_drawdown:.2%}  "
        f"trades {ss.num_trades}  win rate {ss.win_rate_percent:.1f}%  fees ${sm.total_fees_paid:,.2f}{contrib_suffix}"
    )
    for bench in result.benchmarks:
        bm, bs = bench.metrics, bench.trade_statistics
        bench_contrib_suffix = (
            f"  contributed ${bm.total_contributed - result.initial_capital:,.2f}"
            if resolved_contribution_amount
            else ""
        )
        typer.echo(
            f"{bench.label}: total return {bm.total_return:+.2%}  CAGR {bm.cagr:+.2%}  "
            f"Sharpe {bm.sharpe:.2f}  volatility {bm.volatility:.2%}  max DD {bm.max_drawdown:.2%}  "
            f"trades {bs.num_trades}  fees ${bm.total_fees_paid:,.2f}{bench_contrib_suffix}"
        )

    name = _symbols_tag(result.symbols)
    date_range = f"{result.start:%Y-%m-%d}_{result.end:%Y-%m-%d}"
    filename = f"{name}_{res.value}_{date_range}_backtest-{resolved_strategy_name}"
    if isinstance(strategy, SMAThresholdStrategy):
        filename += (
            f"-w{strategy.window}"
            f"-buy{_fmt(strategy.buy_threshold_percent)}x{strategy.buy_confirm_days}"
            f"-sell{_fmt(strategy.sell_threshold_percent)}x{strategy.sell_confirm_days}"
        )
        if strategy.positive_slope_window is not None:
            filename += f"-posSlopeW{strategy.positive_slope_window}"
        if strategy.entry_stop is not None:
            filename += f"-stop{_fmt(abs(strategy.entry_stop.percent))}"
            if strategy.entry_stop.early_profit_guard is not None:
                filename += (
                    f"-guard{_fmt(strategy.entry_stop.early_profit_guard.min_gain_percent)}"
                    f"x{_fmt(strategy.entry_stop.early_profit_guard.stop_above_entry_percent)}"
                )
        if strategy.trailing_stop is not None:
            if isinstance(strategy.trailing_stop, PercentTrailingStop):
                filename += f"-trailPct{_fmt(strategy.trailing_stop.percent)}"
            elif isinstance(strategy.trailing_stop, ChandelierTrailingStop):
                filename += f"-trailAtr{strategy.trailing_stop.period}x{_fmt(strategy.trailing_stop.multiplier)}"
            elif isinstance(strategy.trailing_stop, MilestoneGainCaptureTrailingStop):
                filename += (
                    f"-trailMilestoneGain{_fmt(strategy.trailing_stop.milestone_size_percent)}"
                    f"x{_fmt(strategy.trailing_stop.stop_above_prev_milestone_percent)}"
                )
            elif isinstance(strategy.trailing_stop, GainCaptureTrailingStop):
                filename += (
                    f"-trailGain{_fmt(strategy.trailing_stop.price_rise_percent)}"
                    f"x{_fmt(strategy.trailing_stop.stop_rise_percent)}"
                )
        if strategy.reentry_policy is not None and not isinstance(strategy.reentry_policy, AlwaysReentryPolicy):
            if isinstance(strategy.reentry_policy, StopLossCooldownReentryPolicy):
                filename += f"-reentrySLCooldown{strategy.reentry_policy.cooldown_bars}"
            elif isinstance(strategy.reentry_policy, TrailingStopCooldownReentryPolicy):
                filename += f"-reentryTSCooldown{strategy.reentry_policy.cooldown_bars}"
            elif isinstance(strategy.reentry_policy, StopLossFreshConfirmationReentryPolicy):
                filename += "-reentrySLFresh"
            elif isinstance(strategy.reentry_policy, TrailingStopFreshConfirmationReentryPolicy):
                filename += "-reentryTSFresh"
            elif isinstance(strategy.reentry_policy, StopLossRecoveryReentryPolicy):
                filename += f"-reentrySLRecover{_fmt(strategy.reentry_policy.reentry_buffer_percent)}"
            elif isinstance(strategy.reentry_policy, TrailingStopRecoveryReentryPolicy):
                filename += f"-reentryTSRecover{_fmt(strategy.reentry_policy.reentry_buffer_percent)}"
                if strategy.reentry_policy.milestones_back:
                    filename += f"Back{strategy.reentry_policy.milestones_back}"
    if commission_description != "alpaca":
        filename += f"-{commission_description}"
    if resolved_fill_timing is FillTiming.NEXT_OPEN:
        filename += "-next-open"
    if resolved_allow_fractional_shares:
        filename += "-fractional"
    if resolved_cash_yield_percent is not None:
        filename += f"-cashYield{_fmt(resolved_cash_yield_percent)}"
    if resolved_contribution_amount:
        filename += f"-contrib{_fmt(resolved_contribution_amount)}{resolved_contribution_frequency}"
    path = out / f"{filename}.html"
    EquityChart(result, symbol_info=symbol_info, description=resolved_description).to_html(path, open_browser=not no_open)
    typer.secho(f"Chart written to {path}", fg=typer.colors.GREEN)


@app.command()
def optimize(
    strategy_name: str = typer.Argument(..., help="Strategy to run, e.g. sma-threshold"),
    symbols: list[str] = typer.Argument(..., help="Ticker symbol(s) to backtest, e.g. AAPL"),
    start: datetime = typer.Option(..., "--start", "-s", help="Start date (YYYY-MM-DD)"),
    end: Optional[datetime] = typer.Option(
        None, "--end", "-e", help="End date (YYYY-MM-DD), defaults to now"
    ),
    resolution: str = typer.Option(
        Resolution.D1.value, "--resolution", "-r",
        help="Bar resolution: " + ", ".join(r.value for r in Resolution),
    ),
    window: str = typer.Option(
        "20", "--window", "-w",
        help="SMA window (bars). Fixed value, or start:stop:step to sweep it, e.g. 100:300:50",
    ),
    buy_confirm_days: str = typer.Option("3", "--buy-confirm-days", help="Fixed value or start:stop:step"),
    sell_confirm_days: str = typer.Option("3", "--sell-confirm-days", help="Fixed value or start:stop:step"),
    buy_threshold_percent: str = typer.Option("2.0", "--buy-threshold-percent", help="Fixed value or start:stop:step"),
    sell_threshold_percent: str = typer.Option("2.0", "--sell-threshold-percent", help="Fixed value or start:stop:step"),
    positive_slope_window: Optional[str] = typer.Option(
        None, "--positive-slope-window", help="Fixed value or start:stop:step; omit to disable entirely"
    ),
    stop_loss_percent: Optional[str] = typer.Option(
        None, "--stop-loss-percent", "--initial-stop-loss-percent",
        help="Fixed value or start:stop:step; omit to disable entirely",
    ),
    early_profit_guard_min_gain_percent: Optional[float] = typer.Option(
        None, "--early-profit-guard-min-gain-percent",
        help="Fixed for the whole sweep (not itself sweepable); only with --stop-loss-percent. Requires "
        "--early-profit-guard-stop-above-entry-percent too",
    ),
    early_profit_guard_stop_above_entry_percent: Optional[float] = typer.Option(
        None, "--early-profit-guard-stop-above-entry-percent",
        help="Fixed for the whole sweep (not itself sweepable); only with "
        "--early-profit-guard-min-gain-percent",
    ),
    trailing_stop_mode: Optional[str] = typer.Option(
        None, "--trailing-stop-mode",
        help="Fixed for the whole sweep (not itself sweepable): percent, atr, gain-capture, milestone-gain; "
        "omit to disable",
    ),
    trailing_stop_percent: Optional[str] = typer.Option(
        None, "--trailing-stop-percent",
        help="Fixed value or start:stop:step; only for --trailing-stop-mode percent",
    ),
    trailing_stop_atr_period: str = typer.Option(
        "22", "--trailing-stop-atr-period",
        help="Fixed value or start:stop:step; only for --trailing-stop-mode atr",
    ),
    trailing_stop_atr_multiplier: str = typer.Option(
        "3.0", "--trailing-stop-atr-multiplier",
        help="Fixed value or start:stop:step; only for --trailing-stop-mode atr",
    ),
    trailing_stop_price_rise_percent: Optional[str] = typer.Option(
        None, "--trailing-stop-price-rise-percent",
        help="Fixed value or start:stop:step; only for --trailing-stop-mode gain-capture",
    ),
    trailing_stop_stop_rise_percent: Optional[str] = typer.Option(
        None, "--trailing-stop-stop-rise-percent",
        help="Fixed value or start:stop:step; only for --trailing-stop-mode gain-capture",
    ),
    trailing_stop_milestone_size_percent: Optional[str] = typer.Option(
        None, "--trailing-stop-milestone-size-percent",
        help="Fixed value or start:stop:step; only for --trailing-stop-mode milestone-gain",
    ),
    trailing_stop_stop_above_prev_milestone_percent: Optional[str] = typer.Option(
        None, "--trailing-stop-stop-above-prev-milestone-percent",
        help="Fixed value or start:stop:step; only for --trailing-stop-mode milestone-gain",
    ),
    reentry_policy_name: str = typer.Option(
        "always", "--reentry-policy",
        help="Fixed for the whole sweep (not itself sweepable): always, stop-loss-cooldown, "
        "trailing-stop-cooldown, stop-loss-fresh-confirmation, trailing-stop-fresh-confirmation, "
        "stop-loss-recovery, trailing-stop-recovery",
    ),
    reentry_cooldown_bars: Optional[str] = typer.Option(
        None, "--reentry-cooldown-bars",
        help="Fixed value or start:stop:step; only for --reentry-policy "
        "stop-loss-cooldown/trailing-stop-cooldown",
    ),
    reentry_buffer_percent: Optional[str] = typer.Option(
        None, "--reentry-buffer-percent",
        help="Fixed value or start:stop:step; only for --reentry-policy stop-loss-recovery/trailing-stop-recovery",
    ),
    reentry_recovery_milestones_back: str = typer.Option(
        "0", "--reentry-recovery-milestones-back",
        help="Fixed value or start:stop:step; only for --reentry-policy trailing-stop-recovery",
    ),
    fill_timing: str = typer.Option("close", "--fill-timing", help="close or next_open, fixed for the whole sweep"),
    allow_fractional_shares: bool = typer.Option(False, "--allow-fractional-shares"),
    capital: float = typer.Option(100_000.0, "--capital", help="Starting portfolio cash, fixed for the whole sweep"),
    cash_yield_percent: Optional[str] = typer.Option(
        None, "--cash-yield-percent", help="Fixed value or start:stop:step; omit to disable entirely"
    ),
    commission: str = typer.Option(
        "alpaca", "--commission", help="Commission schedule, fixed for the whole sweep"
    ),
    commission_rate: Optional[float] = typer.Option(None, "--commission-rate"),
    commission_min: float = typer.Option(0.0, "--commission-min"),
    commission_max_percent_of_trade: Optional[float] = typer.Option(None, "--commission-max-percent-of-trade"),
    no_regulatory_fees: bool = typer.Option(False, "--no-regulatory-fees"),
    benchmark: list[str] = typer.Option(
        ["SPY"], "--benchmark",
        help="Benchmark(s), repeatable. SYMBOLS[:MODE] -- see `pf backtest --help` for the full grammar "
        "(baskets via '+', MODE=strategy to run the current strategy on SYMBOLS instead of holding it)",
    ),
    no_benchmark: bool = typer.Option(False, "--no-benchmark"),
    optimize_for: str = typer.Option(
        "sharpe", "--optimize-for", help="Metric to rank combinations by: " + ", ".join(OBJECTIVES)
    ),
    top: int = typer.Option(10, "--top", help="How many top combinations to print to the console"),
    max_combinations: int = typer.Option(
        500, "--max-combinations", help="Confirm before running a sweep bigger than this (use --yes to skip)"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt for a large sweep"),
    out: Path = typer.Option(Path("charts"), "--out", "-o", help="Directory for the HTML report and CSV"),
    no_open: bool = typer.Option(False, "--no-open", help="Don't open the report in a browser"),
) -> None:
    """Sweep a strategy's numeric parameters over ranges and rank every
    combination by a chosen metric -- for answering "what's the best value
    for X" instead of guessing one value at a time with `pf backtest`.

    Turn any flag above into a sweep by giving it start:stop:step instead of
    a single value, e.g. --trailing-stop-atr-period 5:40:5. Any flag left as
    a single value stays fixed across the whole grid. Commission/capital/
    date-range/mode-selector flags (--commission, --capital, --trailing-stop-
    mode, --reentry-policy, --fill-timing) are not sweepable here -- they
    pick which schedule/mode/window applies, not a tunable magnitude within
    one.

    NOTE: this ranks combinations against ONE fixed historical window, so
    the "best" one is in-sample by construction -- it can be an artifact of
    this specific date range rather than a robust edge. Worth a sanity-check
    `pf backtest` run over a different window before trusting it.
    """
    if optimize_for not in OBJECTIVES:
        _fail(f"Unknown --optimize-for '{optimize_for}'. Valid options: {', '.join(OBJECTIVES)}")
    try:
        res = Resolution.parse(resolution)
    except ValueError as exc:
        _fail(str(exc))
    try:
        resolved_fill_timing = FillTiming(fill_timing)
    except ValueError:
        _fail(f"Unknown --fill-timing '{fill_timing}'. Valid options: close, next_open")
    try:
        resolved_commission = resolve_commission(
            commission, commission_rate, commission_min, commission_max_percent_of_trade
        )
    except ValueError as exc:
        _fail(str(exc))

    # Every sweepable flag parsed into its list of values -- length 1 means
    # "fixed" (moves to `fixed` below), length > 1 means "swept" (the
    # Cartesian product of every such list is the actual grid).
    try:
        swept_raw: dict[str, list] = {
            "window": parse_sweep_int(window),
            "buy_confirm_days": parse_sweep_int(buy_confirm_days),
            "sell_confirm_days": parse_sweep_int(sell_confirm_days),
            "buy_threshold_percent": parse_sweep_float(buy_threshold_percent),
            "sell_threshold_percent": parse_sweep_float(sell_threshold_percent),
        }
        if positive_slope_window is not None:
            swept_raw["positive_slope_window"] = parse_sweep_int(positive_slope_window)
        if stop_loss_percent is not None:
            swept_raw["entry_stop_percent"] = parse_sweep_float(stop_loss_percent)
        if trailing_stop_mode is not None:
            mode_key = trailing_stop_mode.strip().lower()
            if mode_key == "percent":
                if trailing_stop_percent is None:
                    _fail("--trailing-stop-percent is required when --trailing-stop-mode is 'percent'")
                swept_raw["trailing_stop_percent"] = parse_sweep_float(trailing_stop_percent)
            elif mode_key == "atr":
                swept_raw["trailing_stop_atr_period"] = parse_sweep_int(trailing_stop_atr_period)
                swept_raw["trailing_stop_atr_multiplier"] = parse_sweep_float(trailing_stop_atr_multiplier)
            elif mode_key == "gain-capture":
                if trailing_stop_price_rise_percent is None or trailing_stop_stop_rise_percent is None:
                    _fail(
                        "--trailing-stop-price-rise-percent and --trailing-stop-stop-rise-percent are "
                        "required when --trailing-stop-mode is 'gain-capture'"
                    )
                swept_raw["trailing_stop_price_rise_percent"] = parse_sweep_float(trailing_stop_price_rise_percent)
                swept_raw["trailing_stop_stop_rise_percent"] = parse_sweep_float(trailing_stop_stop_rise_percent)
            elif mode_key == "milestone-gain":
                if (
                    trailing_stop_milestone_size_percent is None
                    or trailing_stop_stop_above_prev_milestone_percent is None
                ):
                    _fail(
                        "--trailing-stop-milestone-size-percent and "
                        "--trailing-stop-stop-above-prev-milestone-percent are both required when "
                        "--trailing-stop-mode is 'milestone-gain'"
                    )
                swept_raw["trailing_stop_milestone_size_percent"] = parse_sweep_float(
                    trailing_stop_milestone_size_percent
                )
                swept_raw["trailing_stop_stop_above_prev_milestone_percent"] = parse_sweep_float(
                    trailing_stop_stop_above_prev_milestone_percent
                )
            else:
                _fail(
                    f"Unknown --trailing-stop-mode '{trailing_stop_mode}'. "
                    "Valid options: percent, atr, gain-capture, milestone-gain"
                )
        reentry_key = reentry_policy_name.strip().lower()
        if reentry_key in ("stop-loss-cooldown", "trailing-stop-cooldown"):
            if reentry_cooldown_bars is None:
                _fail(f"--reentry-cooldown-bars is required when --reentry-policy is '{reentry_key}'")
            swept_raw["reentry_cooldown_bars"] = parse_sweep_int(reentry_cooldown_bars)
        elif reentry_key in ("stop-loss-recovery", "trailing-stop-recovery"):
            if reentry_buffer_percent is None:
                _fail(f"--reentry-buffer-percent is required when --reentry-policy is '{reentry_key}'")
            swept_raw["reentry_buffer_percent"] = parse_sweep_float(reentry_buffer_percent)
            if reentry_key == "trailing-stop-recovery":
                swept_raw["reentry_recovery_milestones_back"] = parse_sweep_int(reentry_recovery_milestones_back)
        if cash_yield_percent is not None:
            swept_raw["cash_yield_percent"] = parse_sweep_float(cash_yield_percent)
    except ValueError as exc:
        _fail(str(exc))

    swept = {name: values for name, values in swept_raw.items() if len(values) > 1}
    fixed = {name: values[0] for name, values in swept_raw.items() if len(values) == 1}

    if not swept:
        _fail(
            "No parameter range given -- put start:stop:step on at least one flag to sweep it, e.g. "
            "--trailing-stop-atr-period 5:40:5 (use `pf backtest` for a single fixed run)"
        )

    grid_size = 1
    for values in swept.values():
        grid_size *= len(values)
    if grid_size > max_combinations and not yes:
        typer.confirm(
            f"This sweep is {grid_size} combinations (over --max-combinations {max_combinations}). Continue?",
            abort=True,
        )

    strategy_cls = resolve_strategy(strategy_name)
    resolved_end = end or datetime.now()
    source = YahooDataSource()

    # One shared universe/warmup fetch, sized for the LARGEST value any
    # warmup-affecting param could take across the whole grid -- reused as-is
    # for every combo below (a smaller per-combo requirement just leaves a
    # few unused extra bars, same as backtest's warm-up already tolerates).
    max_window = max(swept.get("window", [fixed.get("window", 20)]))
    max_slope_window = max(swept.get("positive_slope_window", [fixed.get("positive_slope_window", 0)]) or [0])
    max_atr_period = (
        max(swept.get("trailing_stop_atr_period", [fixed.get("trailing_stop_atr_period", 0)]))
        if trailing_stop_mode is not None and trailing_stop_mode.strip().lower() == "atr"
        else 0
    )
    worst_case_warmup = max(max_window + max_slope_window, max_atr_period)

    benchmark_specs, external_benchmark_symbols, strategy_mode_benchmark_symbols = _resolve_benchmarks(
        [] if no_benchmark else benchmark
    )
    universe, benchmark_bars, symbol_info, common_start, common_end = _fetch_universe(
        symbols, start, resolved_end, res, external_benchmark_symbols, worst_case_warmup, source,
        strategy_mode_benchmark_symbols,
    )

    param_names = list(swept.keys())
    results: list[SweepResult] = []
    with console.status(f"Running {grid_size} backtests...") as status:
        for i, combo in enumerate(product(*swept.values()), start=1):
            values = dict(zip(param_names, combo))
            params = {**fixed, **values}
            try:
                # This CLI currently only wires up SMAThresholdStrategy's own
                # params (same limitation as `backtest`'s flag mode).
                resolved_trailing_stop = resolve_trailing_stop(
                    trailing_stop_mode,
                    params.get("trailing_stop_percent"),
                    params.get("trailing_stop_atr_period", 22),
                    params.get("trailing_stop_atr_multiplier", 3.0),
                    params.get("trailing_stop_price_rise_percent"),
                    params.get("trailing_stop_stop_rise_percent"),
                    params.get("trailing_stop_milestone_size_percent"),
                    params.get("trailing_stop_stop_above_prev_milestone_percent"),
                )
                # --stop-loss-percent takes a positive magnitude (unchanged CLI
                # convention) -- flipped to the signed offset EntryStop.percent
                # actually stores (see entry_stop.py).
                entry_stop_percent = params.get("entry_stop_percent")
                resolved_entry_stop = resolve_entry_stop(
                    -entry_stop_percent if entry_stop_percent is not None else None,
                    early_profit_guard_min_gain_percent,
                    early_profit_guard_stop_above_entry_percent,
                )
                resolved_reentry_policy = resolve_reentry_policy(
                    reentry_policy_name,
                    params.get("reentry_cooldown_bars"),
                    params.get("reentry_buffer_percent"),
                    params.get("reentry_recovery_milestones_back", 0),
                )
                strategy = strategy_cls(
                    window=params["window"],
                    buy_confirm_days=params["buy_confirm_days"],
                    sell_confirm_days=params["sell_confirm_days"],
                    buy_threshold_percent=params["buy_threshold_percent"],
                    sell_threshold_percent=params["sell_threshold_percent"],
                    positive_slope_window=params.get("positive_slope_window"),
                    entry_stop=resolved_entry_stop,
                    trailing_stop=resolved_trailing_stop,
                    reentry_policy=resolved_reentry_policy,
                )
            except (ValueError, TypeError) as exc:
                _fail(f"Combination {values} is invalid: {exc}")

            engine = BacktestEngine(
                strategy, strategy_name, resolved_commission, commission,
                include_regulatory_fees=not no_regulatory_fees,
                fill_timing=resolved_fill_timing,
                allow_fractional_shares=allow_fractional_shares,
                cash_yield_percent=params.get("cash_yield_percent"),
            )
            result = engine.run(
                universe, initial_capital=capital, benchmark_bars=benchmark_bars, display_start=common_start,
                benchmark_specs=benchmark_specs,
            )
            m, s = result.strategy_metrics, result.strategy_trade_statistics
            results.append(SweepResult(
                params=values, sharpe=m.sharpe, total_return=m.total_return, cagr=m.cagr,
                max_drawdown=m.max_drawdown, calmar=calmar_ratio(m.cagr, m.max_drawdown),
                num_trades=s.num_trades, win_rate_percent=s.win_rate_percent,
            ))
            status.update(f"Running backtests... {i}/{grid_size}")

    results.sort(key=sort_key(optimize_for))

    def _fmt_val(v) -> str:
        return f"{v:g}" if isinstance(v, float) else str(v)

    typer.echo(f"\nTop {min(top, len(results))} of {len(results)} combinations (ranked by {optimize_for}):")
    for i, row in enumerate(results[:top], start=1):
        params_str = ", ".join(f"{k}={_fmt_val(v)}" for k, v in row.params.items())
        typer.echo(
            f"{i:>2}. {params_str}  |  Sharpe {row.sharpe:.2f}  CAGR {row.cagr:+.2%}  "
            f"Return {row.total_return:+.2%}  MaxDD {row.max_drawdown:.2%}  Calmar {row.calmar:.2f}  "
            f"Trades {row.num_trades}  Win {row.win_rate_percent:.1f}%"
        )

    name = _symbols_tag(list(universe.keys()))
    date_range = f"{common_start:%Y-%m-%d}_{common_end:%Y-%m-%d}"
    filename = f"{name}_{res.value}_{date_range}_optimize-{strategy_name}-{'-'.join(param_names)}"
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / f"{filename}.csv"
    write_csv(results, param_names, csv_path)
    typer.secho(f"CSV written to {csv_path}", fg=typer.colors.GREEN)

    fixed_summary = [(k, _fmt_val(v)) for k, v in fixed.items()]
    html_path = out / f"{filename}.html"
    render_optimize_report(
        html_path,
        strategy_name=strategy_name,
        symbols=list(universe.keys()),
        start=common_start,
        end=common_end,
        swept=swept,
        fixed_summary=fixed_summary,
        objective=optimize_for,
        rows=results,
        open_browser=not no_open,
    )
    typer.secho(f"Report written to {html_path}", fg=typer.colors.GREEN)


def _symbols_tag(symbols: list[str]) -> str:
    # Mirrors _strategy_label's own >3-symbols cutoff in equity.py -- past
    # that, spelling out every ticker makes the filename unreadably long
    # (e.g. a 13-symbol tactical-allocation universe), so it collapses to
    # just a count instead. The full list is still in the report itself
    # (Configuration table, page header), so nothing is lost, just not
    # repeated in the filename.
    if len(symbols) > 3:
        return f"{len(symbols)}-symbols"
    return "-".join(symbols)


def _fmt(value: float) -> str:
    return f"{value:g}"


def _fail(message: str) -> None:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
