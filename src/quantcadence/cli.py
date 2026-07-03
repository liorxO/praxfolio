from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import typer

from quantcadence.charts import IndicatorTrace, PriceChart
from quantcadence.data import DataSourceError, YahooDataSource
from quantcadence.indicators import bollinger_bands
from quantcadence.indicators import sma as compute_sma
from quantcadence.models import BarSeries, Basis, DataRequest, Resolution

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


def _fail(message: str) -> None:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
