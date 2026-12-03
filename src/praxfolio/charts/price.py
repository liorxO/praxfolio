from __future__ import annotations

import webbrowser
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from praxfolio.indicators import apply_basis
from praxfolio.models import Basis, BarSeries

from .equity import FONT_FAMILY, LIGHT_THEME, _with_alpha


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
        # Raw (as-traded) OHLC, not the split-adjusted bars.df columns --
        # see BarSeries.raw_closes for why the adjusted scale alone can look
        # like billions of dollars for a heavily reverse-split symbol
        # (UVXY, SOXS, ...) once enough history is in view.
        raw = bars.raw_ohlc
        fig.add_trace(
            go.Candlestick(
                x=raw.index,
                open=raw["open"],
                high=raw["high"],
                low=raw["low"],
                close=raw["close"],
                name=bars.symbol,
                showlegend=False,
                increasing_line_color=LIGHT_THEME.status_good,
                decreasing_line_color=LIGHT_THEME.status_critical,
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
                    marker_color=_with_alpha(LIGHT_THEME.categorical[1], 0.5),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
        colors_by_group: dict[str, str] = {}
        palette = cycle(LIGHT_THEME.categorical)
        for trace in indicators or []:
            color = colors_by_group.setdefault(trace.group, next(palette))
            fig.add_trace(
                go.Scatter(
                    x=bars.df.index,
                    # Converted onto the same raw scale as the candlestick
                    # above (see BarSeries.to_raw) -- these overlay the SAME
                    # $ y-axis, and an SMA/Bollinger-Band value computed from
                    # bars.closes would otherwise be wildly off-scale from a
                    # heavily reverse-split symbol's now-raw candles.
                    y=bars.to_raw(trace.values),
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
            paper_bgcolor=LIGHT_THEME.page_bg,
            plot_bgcolor=LIGHT_THEME.surface,
            font=dict(family=FONT_FAMILY, color=LIGHT_THEME.ink_primary),
            colorway=LIGHT_THEME.categorical,
            legend=dict(groupclick="togglegroup"),
            hovermode="x",
        )
        fig.update_xaxes(gridcolor=LIGHT_THEME.gridline, zerolinecolor=LIGHT_THEME.axis_line,
                         showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1)
        fig.update_yaxes(gridcolor=LIGHT_THEME.gridline, zerolinecolor=LIGHT_THEME.axis_line)
        fig.update_yaxes(title_text="Price", row=1, col=1)
        if show_volume:
            fig.update_yaxes(title_text="Volume", row=2, col=1)
        return fig

    @staticmethod
    def _overlay(series: list[BarSeries], basis: Basis = Basis.PRICE) -> go.Figure:
        fig = go.Figure()
        for bars in series:
            # Basis.PRICE shows a literal $ price, so it needs the raw/
            # as-traded close (see BarSeries.raw_closes) or a heavily
            # reverse-split symbol reads as billions of dollars. INDEXED/
            # RETURN/LOG_RETURN all divide by this series' own first value
            # (see apply_basis) and NEED the split-adjusted close instead --
            # raw would fake a huge jump/drop at every split inside the
            # displayed window, which adjusted is specifically built to
            # avoid.
            prices = bars.raw_closes if basis is Basis.PRICE else bars.closes
            fig.add_trace(
                go.Scatter(
                    x=bars.df.index,
                    y=apply_basis(prices, basis),
                    mode="lines",
                    name=bars.symbol,
                )
            )
        fig.update_layout(
            title=_title(series),
            yaxis_title=basis.axis_label,
            template="plotly_white",
            paper_bgcolor=LIGHT_THEME.page_bg,
            plot_bgcolor=LIGHT_THEME.surface,
            font=dict(family=FONT_FAMILY, color=LIGHT_THEME.ink_primary),
            colorway=LIGHT_THEME.categorical,
            legend_title_text="Symbol",
            hovermode="x unified",
        )
        fig.update_xaxes(gridcolor=LIGHT_THEME.gridline, zerolinecolor=LIGHT_THEME.axis_line,
                         showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1)
        fig.update_yaxes(gridcolor=LIGHT_THEME.gridline, zerolinecolor=LIGHT_THEME.axis_line)
        return fig


def _title(series: list[BarSeries]) -> str:
    symbols = ", ".join(b.symbol for b in series)
    first = series[0]
    return (
        f"{symbols} — {first.resolution.value} bars, "
        f"{first.start:%Y-%m-%d} to {first.end:%Y-%m-%d}"
    )
