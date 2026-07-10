from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import typer

from quantcadence.backtest import BacktestEngine, FillTiming, load_config, resolve_commission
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
    window: int = typer.Option(20, "--window", "-w", help="SMA window (bars) the threshold/slope rules use"),
    slope_threshold_percent: Optional[float] = typer.Option(
        None, "--slope-threshold-percent",
        help="Only buy when the SMA's bar-over-bar percent change exceeds this (e.g. 0 = any rise); "
        "omit to disable the slope gate (gates entries only, never exits)",
    ),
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
    stop_loss_percent: Optional[float] = typer.Option(
        None, "--stop-loss-percent",
        help="Hard exit if close falls this percent below the entry price; fires immediately, no confirm-days",
    ),
    fill_timing: str = typer.Option(
        "close", "--fill-timing",
        help="close (fills at the confirming bar's close) or next_open (fills at the next bar's open)",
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
            # This CLI currently only wires up SMAThresholdStrategy's own params;
            # a second registered strategy with different params would need its
            # own flag-mapping branch here rather than blind **kwargs.
            strategy_cls = resolve_strategy(strategy_name)
            strategy = strategy_cls(
                window=window,
                slope_threshold_percent=slope_threshold_percent,
                buy_confirm_days=buy_confirm_days,
                sell_confirm_days=sell_confirm_days,
                buy_threshold_percent=buy_threshold_percent,
                sell_threshold_percent=sell_threshold_percent,
                stop_loss_percent=stop_loss_percent,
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
        commission_description = commission
        resolved_include_regulatory_fees = not no_regulatory_fees
        benchmark_symbols = [] if no_benchmark else benchmark

    resolved_end = resolved_end or datetime.now()
    source = YahooDataSource()
    universe: dict[str, BarSeries] = {}
    for symbol in resolved_symbols:
        try:
            request = DataRequest(symbol=symbol, start=resolved_start, end=resolved_end, resolution=res)
            bars = source.get_bars(request)
        except (DataSourceError, ValueError) as exc:
            _fail(str(exc))
        universe[bars.symbol] = bars
        typer.echo(
            f"{bars.symbol}: {len(bars)} bars ({bars.start:%Y-%m-%d} to "
            f"{bars.end:%Y-%m-%d}), last close {bars.closes.iloc[-1]:.2f}"
        )

    benchmark_bars: dict[str, BarSeries] = {}
    for symbol in benchmark_symbols:
        if symbol.strip().upper() in universe:
            continue  # already part of the traded universe
        try:
            request = DataRequest(symbol=symbol, start=resolved_start, end=resolved_end, resolution=res)
            bars = source.get_bars(request)
        except (DataSourceError, ValueError) as exc:
            _fail(str(exc))
        benchmark_bars[bars.symbol] = bars

    engine = BacktestEngine(
        strategy,
        resolved_strategy_name,
        resolved_commission,
        commission_description,
        include_regulatory_fees=resolved_include_regulatory_fees,
        fill_timing=resolved_fill_timing,
    )
    result = engine.run(universe, initial_capital=resolved_capital, benchmark_bars=benchmark_bars)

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
        if strategy.slope_threshold_percent is not None:
            filename += f"-slope{_fmt(strategy.slope_threshold_percent)}"
        if strategy.stop_loss_percent is not None:
            filename += f"-stop{_fmt(strategy.stop_loss_percent)}"
    if commission_description != "alpaca":
        filename += f"-{commission_description}"
    if resolved_fill_timing is FillTiming.NEXT_OPEN:
        filename += "-next-open"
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
