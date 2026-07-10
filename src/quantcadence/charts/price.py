from __future__ import annotations

import webbrowser
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path

import pandas as pd
import plotly.colors
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quantcadence.indicators import apply_basis
from quantcadence.models import Basis, BarSeries

_PALETTE = plotly.colors.qualitative.Plotly


@dataclass
class IndicatorTrace:
    """A single named line to overlay on the price row of a candlestick chart.

    Traces sharing a `group` share one color and one legend entry — used so
    a Bollinger Bands instance (upper/mid/lower) reads as one indicator
    instead of three unrelated lines.
    """

    name: str
    values: pd.Series
    group: str
    dash: str | None = None
    show_in_legend: bool = True


class PriceChart:
    """Price chart for one or more bar series.

    A single series renders as candlesticks, optionally with a volume
    subplot below; multiple series render as an overlay of close prices
    for comparison.
    """

    def __init__(
        self,
        series: list[BarSeries],
        indicators: list[IndicatorTrace] | None = None,
        show_volume: bool = False,
        basis: Basis = Basis.PRICE,
    ) -> None:
        if not series:
            raise ValueError("PriceChart needs at least one BarSeries")
        self.series = series
        self.indicators = indicators or []
        self.show_volume = show_volume
        self.basis = basis

    def build(self) -> go.Figure:
        if len(self.series) == 1:
            return self._candlestick(self.series[0], self.indicators, self.show_volume)
        if self.indicators:
            raise ValueError("Indicator overlays are only supported for single-symbol charts")
        return self._overlay(self.series, self.basis)

    def to_html(self, path: Path, open_browser: bool = False) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.build().write_html(str(path))
        if open_browser:
            webbrowser.open(path.resolve().as_uri())
        return path

    @staticmethod
    def _candlestick(
        bars: BarSeries,
        indicators: list[IndicatorTrace] | None = None,
        show_volume: bool = False,
    ) -> go.Figure:
        if show_volume:
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                row_heights=[0.75, 0.25],
            )
        else:
            fig = make_subplots(rows=1, cols=1)
        fig.add_trace(
            go.Candlestick(
                x=bars.df.index,
                open=bars.df["open"],
                high=bars.df["high"],
                low=bars.df["low"],
                close=bars.df["close"],
                name=bars.symbol,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        if show_volume:
            fig.add_trace(
                go.Bar(
                    x=bars.df.index,
                    y=bars.volumes,
                    name="Volume",
                    marker_color="rgba(100, 120, 160, 0.5)",
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
        colors_by_group: dict[str, str] = {}
        palette = cycle(_PALETTE)
        for trace in indicators or []:
            color = colors_by_group.setdefault(trace.group, next(palette))
            fig.add_trace(
                go.Scatter(
                    x=bars.df.index,
                    y=trace.values,
                    mode="lines",
                    name=trace.name,
                    legendgroup=trace.group,
                    showlegend=trace.show_in_legend,
                    line=dict(width=1, dash=trace.dash, color=color),
                ),
                row=1,
                col=1,
            )
        fig.update_layout(
            title=_title([bars]),
            xaxis_rangeslider_visible=False,
            template="plotly_white",
            legend=dict(groupclick="togglegroup"),
            hovermode="x",
        )
        fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1)
        fig.update_yaxes(title_text="Price", row=1, col=1)
        if show_volume:
            fig.update_yaxes(title_text="Volume", row=2, col=1)
        return fig

    @staticmethod
    def _overlay(series: list[BarSeries], basis: Basis = Basis.PRICE) -> go.Figure:
        fig = go.Figure()
        for bars in series:
            fig.add_trace(
                go.Scatter(
                    x=bars.df.index,
                    y=apply_basis(bars.closes, basis),
                    mode="lines",
                    name=bars.symbol,
                )
            )
        fig.update_layout(
            title=_title(series),
            yaxis_title=basis.axis_label,
            template="plotly_white",
            legend_title_text="Symbol",
            hovermode="x unified",
        )
        fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1)
        return fig


def _title(series: list[BarSeries]) -> str:
    symbols = ", ".join(b.symbol for b in series)
    first = series[0]
    return (
        f"{symbols} — {first.resolution.value} bars, "
        f"{first.start:%Y-%m-%d} to {first.end:%Y-%m-%d}"
    )
