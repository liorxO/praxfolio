from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich.console import Console

from quantcadence.backtest import (
    AlwaysReentryPolicy,
    BacktestEngine,
    ChandelierTrailingStop,
    CooldownReentryPolicy,
    FillTiming,
    FreshConfirmationReentryPolicy,
    GainCaptureTrailingStop,
    PercentTrailingStop,
    SteppedGainCaptureTrailingStop,
    load_config,
    resolve_commission,
    resolve_reentry_policy,
    resolve_trailing_stop,
)
from quantcadence.charts import EquityChart, IndicatorTrace, PriceChart
from quantcadence.data import DataSourceError, YahooDataSource
from quantcadence.indicators import bollinger_bands
from quantcadence.indicators import sma as compute_sma
from quantcadence.models import BarSeries, Basis, DataRequest, Resolution
from quantcadence.strategies import SMAThresholdStrategy, resolve_strategy

app = typer.Typer(
    help="QuantCadence — market data and strategy backtesting toolkit.",
    no_args_is_help=True,
)
# Data fetches (Yahoo Finance over the network) and the walk itself can take
# a few seconds with zero terminal output otherwise -- a spinner gives
# immediate feedback that something is happening rather than an apparent hang.
console = Console()


@app.callback()
def main() -> None:
    """QuantCadence — market data and strategy backtesting toolkit."""
    # Forces Typer to keep subcommand mode ("qc show ...") even while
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
            f"{bars.end:%Y-%m-%d}), last close {bars.closes.iloc[-1]:.2f}"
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

    name = "-".join(b.symbol for b in series)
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
        "Also usable as the initial floor before a stepped-gain trailing stop's first milestone -- see "
        "--trailing-stop-mode stepped-gain -- hence the second name, same option either way",
    ),
    trailing_stop_mode: Optional[str] = typer.Option(
        None, "--trailing-stop-mode",
        help="Trailing stop type: percent, atr, gain-capture, or stepped-gain; omit to disable",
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
        help="The price rise percent (since entry) this rule reacts to -- continuously for gain-capture, or as "
        "the milestone size for stepped-gain; only for those two --trailing-stop-mode values",
    ),
    trailing_stop_stop_rise_percent: Optional[float] = typer.Option(
        None, "--trailing-stop-stop-rise-percent",
        help="The percent the stop rises for that same price rise (must be less than "
        "--trailing-stop-price-rise-percent) -- continuously for gain-capture, or compounded onto the "
        "previous milestone's stop for stepped-gain; only for those two --trailing-stop-mode values",
    ),
    reentry_policy_name: str = typer.Option(
        "always", "--reentry-policy",
        help="Re-entry restriction after an exit: always, cooldown, fresh-confirmation",
    ),
    reentry_cooldown_bars: Optional[int] = typer.Option(
        None, "--reentry-cooldown-bars",
        help="Bars to block re-entry after a trailing-stop exit; only for --reentry-policy cooldown",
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
        ["SPY"], "--benchmark", help="Market-index benchmark symbol(s) to compare against, repeatable"
    ),
    no_benchmark: bool = typer.Option(
        False, "--no-benchmark",
        help="Skip fetching external benchmark symbols (the same-universe buy & hold is always included)",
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

    Flag mode:   qc backtest sma-threshold AAPL MSFT --start 2024-01-01 [options]
    Config mode: qc backtest --config strategy.toml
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
    else:
        if not symbols:
            _fail("At least one symbol is required")
        if start is None:
            _fail("--start is required in flag mode")
        try:
            res = Resolution.parse(resolution)
        except ValueError as exc:
            _fail(str(exc))
        try:
            resolved_trailing_stop = resolve_trailing_stop(
                trailing_stop_mode,
                trailing_stop_percent,
                trailing_stop_atr_period,
                trailing_stop_atr_multiplier,
                trailing_stop_price_rise_percent,
                trailing_stop_stop_rise_percent,
            )
            resolved_reentry_policy = resolve_reentry_policy(reentry_policy_name, reentry_cooldown_bars)
            # This CLI currently only wires up SMAThresholdStrategy's own params;
            # a second registered strategy with different params would need its
            # own flag-mapping branch here rather than blind **kwargs.
            strategy_cls = resolve_strategy(strategy_name)
            strategy = strategy_cls(
                window=window,
                buy_confirm_days=buy_confirm_days,
                sell_confirm_days=sell_confirm_days,
                buy_threshold_percent=buy_threshold_percent,
                sell_threshold_percent=sell_threshold_percent,
                positive_slope_window=positive_slope_window,
                stop_loss_percent=stop_loss_percent,
                trailing_stop=resolved_trailing_stop,
                reentry_policy=resolved_reentry_policy,
            )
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
        benchmark_symbols = [] if no_benchmark else benchmark

    resolved_end = resolved_end or datetime.now()
    source = YahooDataSource()
    universe: dict[str, BarSeries] = {}
    for symbol in resolved_symbols:
        try:
            request = DataRequest(symbol=symbol, start=resolved_start, end=resolved_end, resolution=res)
            with console.status(f"Fetching {symbol}..."):
                bars = source.get_bars(request)
        except (DataSourceError, ValueError) as exc:
            _fail(str(exc))
        universe[bars.symbol] = bars

    benchmark_bars: dict[str, BarSeries] = {}
    for symbol in benchmark_symbols:
        if symbol.strip().upper() in universe:
            continue  # already part of the traded universe
        try:
            request = DataRequest(symbol=symbol, start=resolved_start, end=resolved_end, resolution=res)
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
            f"{bars.end:%Y-%m-%d}), last close {bars.closes.iloc[-1]:.2f}"
        )

    # Fetches extra history before common_start purely so the strategy's own
    # rolling-window indicators (e.g. an SMA) have a real value from day 1 of
    # the displayed range, instead of needing `window` days to elapse first
    # -- see Strategy.warmup_bars. Only the traded universe needs this
    # (benchmarks are plain buy & hold, warmup_bars=0); a failure here is
    # non-fatal since warm-up is an enhancement, not a hard requirement, so
    # it's skipped with a warning rather than failing the whole command.
    warmup_bars = max(
        strategy.warmup_bars,
        strategy.trailing_stop.warmup_bars if strategy.trailing_stop is not None else 0,
    )
    if warmup_bars > 0:
        warmup_start = common_start - timedelta(days=res.warmup_calendar_days(warmup_bars))
        for symbol in list(universe):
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
            extended_df = pd.concat([warmup_only, universe[symbol].df])
            universe[symbol] = BarSeries(symbol=symbol, resolution=universe[symbol].resolution, df=extended_df)

    engine = BacktestEngine(
        strategy,
        resolved_strategy_name,
        resolved_commission,
        commission_description,
        include_regulatory_fees=resolved_include_regulatory_fees,
        fill_timing=resolved_fill_timing,
        allow_fractional_shares=resolved_allow_fractional_shares,
    )
    with console.status("Running backtest..."):
        result = engine.run(
            universe, initial_capital=resolved_capital, benchmark_bars=benchmark_bars, display_start=common_start
        )

    sm, ss = result.strategy_metrics, result.strategy_trade_statistics
    typer.echo(
        f"Strategy:  total return {sm.total_return:+.2%}  CAGR {sm.cagr:+.2%}  "
        f"Sharpe {sm.sharpe:.2f}  max DD {sm.max_drawdown:.2%}  trades {ss.num_trades}  "
        f"win rate {ss.win_rate_percent:.1f}%  fees ${sm.total_fees_paid:,.2f}"
    )
    for bench in result.benchmarks:
        bm, bs = bench.metrics, bench.trade_statistics
        typer.echo(
            f"{bench.label}: total return {bm.total_return:+.2%}  CAGR {bm.cagr:+.2%}  "
            f"Sharpe {bm.sharpe:.2f}  max DD {bm.max_drawdown:.2%}  trades {bs.num_trades}  "
            f"fees ${bm.total_fees_paid:,.2f}"
        )

    name = "-".join(result.symbols)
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
        if strategy.stop_loss_percent is not None:
            filename += f"-stop{_fmt(strategy.stop_loss_percent)}"
        if strategy.trailing_stop is not None:
            if isinstance(strategy.trailing_stop, PercentTrailingStop):
                filename += f"-trailPct{_fmt(strategy.trailing_stop.percent)}"
            elif isinstance(strategy.trailing_stop, ChandelierTrailingStop):
                filename += f"-trailAtr{strategy.trailing_stop.period}x{_fmt(strategy.trailing_stop.multiplier)}"
            elif isinstance(strategy.trailing_stop, SteppedGainCaptureTrailingStop):
                filename += (
                    f"-trailStepGain{_fmt(strategy.trailing_stop.price_rise_percent)}"
                    f"x{_fmt(strategy.trailing_stop.stop_rise_percent)}"
                )
            elif isinstance(strategy.trailing_stop, GainCaptureTrailingStop):
                filename += (
                    f"-trailGain{_fmt(strategy.trailing_stop.price_rise_percent)}"
                    f"x{_fmt(strategy.trailing_stop.stop_rise_percent)}"
                )
        if strategy.reentry_policy is not None and not isinstance(strategy.reentry_policy, AlwaysReentryPolicy):
            if isinstance(strategy.reentry_policy, CooldownReentryPolicy):
                filename += f"-reentryCooldown{strategy.reentry_policy.cooldown_bars}"
            elif isinstance(strategy.reentry_policy, FreshConfirmationReentryPolicy):
                filename += "-reentryFresh"
    if commission_description != "alpaca":
        filename += f"-{commission_description}"
    if resolved_fill_timing is FillTiming.NEXT_OPEN:
        filename += "-next-open"
    if resolved_allow_fractional_shares:
        filename += "-fractional"
    path = out / f"{filename}.html"
    EquityChart(result).to_html(path, open_browser=not no_open)
    typer.secho(f"Chart written to {path}", fg=typer.colors.GREEN)


def _fmt(value: float) -> str:
    return f"{value:g}"


def _fail(message: str) -> None:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
