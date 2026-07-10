from __future__ import annotations

import math
import webbrowser
from dataclasses import fields
from pathlib import Path

import plotly.graph_objects as go
import plotly.offline as pyo

from quantcadence.backtest import BacktestResult, Benchmark, Metrics, Trade, TradeStatistics
from quantcadence.strategies import Strategy

# ---- Design tokens (dataviz skill reference palette + Apple system font stack) ----
FONT_FAMILY = "system-ui, -apple-system, 'Segoe UI', sans-serif"
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"
BORDER = "rgba(11,11,11,0.10)"
TABLE_OUTER_BORDER = "rgba(11,11,11,0.30)"
TABLE_HEADER_FILL = "rgba(11,11,11,0.035)"
CATEGORICAL = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
STATUS_GOOD = "#0ca30c"
STATUS_SERIOUS = "#ec835a"
STATUS_CRITICAL = "#d03b3b"

_MARKER_GLYPHS = {"arrow-up": "▲", "arrow-down": "▼", "x": "✕"}

# No modebar / no drag-zoom / no scroll-zoom -- revisit later per request.
_CHART_CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "responsive": True}

_METRICS_ROWS = [
    ("Total Return", "total_return", lambda v: f"{v:+.2%}"),
    ("CAGR", "cagr", lambda v: f"{v:+.2%}"),
    ("Sharpe Ratio", "sharpe", lambda v: f"{v:.2f}"),
    ("Max Drawdown", "max_drawdown", lambda v: f"{v:.2%}"),
    ("Fees Paid", "total_fees_paid", lambda v: f"${v:,.2f}"),
]
_STATS_ROWS = [
    ("Trades (Total)", "num_trades", lambda v: f"{v}"),
    ("Trades (Still Open)", "num_open_trades", lambda v: f"{v}"),
    ("Winning Trades", "num_winning_trades", lambda v: f"{v}"),
    ("Losing Trades", "num_losing_trades", lambda v: f"{v}"),
    ("Win Rate", "win_rate_percent", lambda v: f"{v:.1f}%"),
    ("Average Win", "average_win_percent", lambda v: f"{v:+.2f}%"),
    ("Average Loss", "average_loss_percent", lambda v: f"{v:+.2f}%"),
    ("Payoff Ratio", "payoff_ratio", lambda v: f"{v:.2f}"),
    ("Profit Factor", "profit_factor", lambda v: f"{v:.2f}"),
    ("Gross Profit", "gross_profit", lambda v: f"${v:,.2f}"),
    ("Gross Loss", "gross_loss", lambda v: f"${v:,.2f}"),
    ("Total P&L", "total_pnl", lambda v: f"${v:,.2f}"),
    ("Average Trade", "average_trade_percent", lambda v: f"{v:+.2f}%"),
    ("Expectancy", "expectancy_percent", lambda v: f"{v:+.2f}%"),
    ("Avg Holding Period", "average_holding_period_days", lambda v: f"{v:.1f} days"),
    ("Max Consecutive Wins", "max_consecutive_wins", lambda v: f"{v}"),
    ("Max Consecutive Losses", "max_consecutive_losses", lambda v: f"{v}"),
    ("Avg R-Multiple", "average_r_multiple", lambda v: f"{v:.2f}R"),
    ("Avg Favorable Excursion (MFE)", "average_favorable_excursion_percent", lambda v: f"{v:+.2f}%"),
    ("Avg Adverse Excursion (MAE)", "average_adverse_excursion_percent", lambda v: f"{v:+.2f}%"),
    ("Best Trade", "best_trade", lambda v: _trade_summary(v)),
    ("Worst Trade", "worst_trade", lambda v: _trade_summary(v)),
]

_PAGE_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 32px 16px 64px;
    background: #f9f9f7;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    color: #0b0b0b;
    display: flex;
    flex-direction: column;
    align-items: center;
  }}
  .card {{
    width: 100%;
    max-width: 1188px;
    background: #fcfcfb;
    border-radius: 20px;
    border: 1px solid rgba(11,11,11,0.08);
    box-shadow: 0 1px 3px rgba(11,11,11,0.06), 0 8px 24px rgba(11,11,11,0.04);
    padding: 24px 28px;
    margin-bottom: 20px;
  }}
  .card-title {{
    font-size: 16px;
    font-weight: 700;
    color: #52514e;
    letter-spacing: 0.01em;
    margin-bottom: 10px;
  }}
  .header-card {{ padding: 28px 28px 24px; }}
  .header-symbol {{ font-size: 30px; font-weight: 700; letter-spacing: -0.01em; }}
  .header-strategy {{ font-size: 16px; color: #52514e; margin-top: 4px; }}
  .header-meta {{ font-size: 13px; color: #898781; margin-top: 10px; }}
  .legend-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 14px;
  }}
  .legend-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(11,11,11,0.04);
    border: 1px solid rgba(11,11,11,0.08);
    border-radius: 999px;
    padding: 5px 12px 5px 8px;
    font-size: 12px;
    color: #52514e;
    line-height: 1;
  }}
  .legend-swatch {{
    width: 10px;
    height: 10px;
    border-radius: 3px;
    flex: none;
  }}
  .legend-glyph {{
    font-size: 12px;
    line-height: 1;
    flex: none;
  }}
  .table-wrap {{
    border-radius: 14px;
    overflow: hidden;
    border: 1.5px solid rgba(11,11,11,0.30);
  }}
</style>
</head>
<body>
<script>{plotlyjs}</script>
{cards}
</body>
</html>
"""


class EquityChart:
    """Backtest report as a stack of independently-styled cards: a hero
    header, price+indicator panel, equity curve, drawdown, and (below the
    graphs, per design) configuration and statistics tables. Each panel is
    its own Plotly figure -- gives every graph its own legend and lets each
    card get a clean rounded border, rather than fighting one shared
    multi-row figure. Hover uses Plotly's native per-trace "x" hover (a
    colored dot + label per line at the cursor's x) rather than a custom JS
    tooltip -- an earlier custom-JS version was laggy (Plotly.restyle on
    every hover event) and double-displayed alongside marker hover, so this
    reverts to the native, fast behavior. True rounded-corner hover boxes
    aren't achievable through Plotly's config either way.
    """

    def __init__(self, result: BacktestResult) -> None:
        self.result = result

    def to_html(self, path: Path, open_browser: bool = False) -> Path:
        r = self.result
        graph_sections: list[tuple[str, go.Figure, list[tuple[str, str, str]]]] = []

        price = self._price_figure()
        if price is not None:
            graph_sections.append(("Price", *price))
        graph_sections.append(("Equity", *self._equity_figure()))
        graph_sections.append(("Drawdown", *self._drawdown_figure()))

        cards = [_header_card_html(r)]
        for label, fig, legend_items in graph_sections:
            frag = fig.to_html(full_html=False, include_plotlyjs=False, config=_CHART_CONFIG)
            legend_html = _legend_row_html(legend_items)
            cards.append(f'<div class="card"><div class="card-title">{label}</div>{legend_html}{frag}</div>')

        for label, fig in [("Configuration", self._config_table()), ("Statistics", self._stats_table())]:
            frag = fig.to_html(full_html=False, include_plotlyjs=False, config=_CHART_CONFIG)
            cards.append(
                f'<div class="card"><div class="card-title">{label}</div>'
                f'<div class="table-wrap">{frag}</div></div>'
            )

        page = _PAGE_TEMPLATE.format(
            title=f"{'-'.join(r.symbols)} backtest",
            plotlyjs=pyo.get_plotlyjs(),
            cards="\n".join(cards),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page, encoding="utf-8")
        if open_browser:
            webbrowser.open(path.resolve().as_uri())
        return path

    def _price_figure(self) -> tuple[go.Figure, list[tuple[str, str, str]]] | None:
        r = self.result
        if len(r.symbols) != 1:
            return None
        symbol = r.symbols[0]
        fig = go.Figure()
        legend_items: list[tuple[str, str, str]] = []
        _add_line(fig, r.price_by_symbol[symbol].index, r.price_by_symbol[symbol],
                  f"{symbol} price", INK_SECONDARY, width=1.5)
        legend_items.append((f"{symbol} price", INK_SECONDARY, "line"))
        for i, (name, series) in enumerate(r.indicators_by_symbol.get(symbol, {}).items()):
            color = CATEGORICAL[i % len(CATEGORICAL)]
            _add_line(fig, series.index, series, name, color)
            legend_items.append((name, color, "line"))
        legend_items += _add_trade_markers(fig, r.trades, r.price_by_symbol[symbol])
        fig.update_layout(**_layout_kwargs(yaxis_title="Price ($)"))
        _style_axes(fig)
        return fig, legend_items

    def _equity_figure(self) -> tuple[go.Figure, list[tuple[str, str, str]]]:
        r = self.result
        fig = go.Figure()
        legend_items: list[tuple[str, str, str]] = [("Strategy", CATEGORICAL[0], "line")]
        _add_line(fig, r.strategy_equity.index, r.strategy_equity, "Strategy", CATEGORICAL[0])
        for i, bench in enumerate(r.benchmarks, start=1):
            color = CATEGORICAL[i % len(CATEGORICAL)]
            _add_line(fig, bench.equity.index, bench.equity, bench.label, color, dash="dot")
            legend_items.append((bench.label, color, "line"))
        fig.update_layout(**_layout_kwargs(yaxis_title="Equity ($)"))
        _style_axes(fig)
        return fig, legend_items

    def _drawdown_figure(self) -> tuple[go.Figure, list[tuple[str, str, str]]]:
        r = self.result
        fig = go.Figure()
        legend_items: list[tuple[str, str, str]] = [("Strategy", CATEGORICAL[0], "line")]
        strategy_dd = r.strategy_equity / r.strategy_equity.cummax() - 1.0
        _add_line(fig, strategy_dd.index, strategy_dd, "Strategy", CATEGORICAL[0], width=1.5,
                  fill="tozeroy", fillcolor=_with_alpha(CATEGORICAL[0], 0.12), value_format=".2%")
        for i, bench in enumerate(r.benchmarks, start=1):
            color = CATEGORICAL[i % len(CATEGORICAL)]
            bench_dd = bench.equity / bench.equity.cummax() - 1.0
            _add_line(fig, bench_dd.index, bench_dd, bench.label, color, width=1.5, dash="dot",
                      value_format=".2%")
            legend_items.append((bench.label, color, "line"))
        fig.update_layout(**_layout_kwargs(yaxis_title="Drawdown"))
        fig.update_yaxes(tickformat=".0%")
        _style_axes(fig)
        return fig, legend_items

    def _config_table(self) -> go.Figure:
        r = self.result
        rows: list[tuple[str, str]] = [
            ("Symbols", ", ".join(r.symbols)),
            ("Strategy", f"{r.strategy_name} ({type(r.strategy).__name__})"),
            ("Resolution (Candle)", r.resolution.display_name),
            ("Date Range", f"{r.start:%Y-%m-%d} to {r.end:%Y-%m-%d}"),
            ("Initial Capital", f"${r.initial_capital:,.2f}"),
            ("Commission", r.commission_description),
            ("Regulatory Fees (SEC/FINRA)", "Included" if r.include_regulatory_fees else "Excluded"),
            ("Fill Timing", "Close" if r.fill_timing.value == "close" else "Next Bar Open"),
            ("Benchmarks", ", ".join(b.label for b in r.benchmarks) or "None"),
        ]
        rows += _strategy_param_rows(r.strategy)
        rows.append(("Report Generated", r.generated_at.strftime("%Y-%m-%d %H:%M:%S")))
        return _key_value_table(rows, "Configuration")

    def _stats_table(self) -> go.Figure:
        r = self.result
        columns: list[Benchmark | None] = [None, *r.benchmarks]  # None = the strategy's own column
        headers = ["Statistic", "Strategy", *(b.label for b in r.benchmarks)]

        def cell(bench: Benchmark | None, field: str, formatter) -> str:
            metrics: Metrics = r.strategy_metrics if bench is None else bench.metrics
            stats: TradeStatistics = r.strategy_trade_statistics if bench is None else bench.trade_statistics
            value = getattr(metrics, field) if hasattr(metrics, field) else getattr(stats, field)
            if isinstance(value, float):
                if math.isnan(value):
                    return "N/A"
                if math.isinf(value):
                    return "∞"
            return formatter(value)

        all_rows = _METRICS_ROWS + _STATS_ROWS
        cell_values = [[label for label, _, _ in all_rows]]
        for bench in columns:
            cell_values.append([cell(bench, field, fmt) for _, field, fmt in all_rows])

        n_rows = len(all_rows)
        table = go.Table(
            header=dict(
                values=[f"<b>{h}</b>" for h in headers], fill_color=TABLE_HEADER_FILL,
                font=dict(family=FONT_FAMILY, size=14, color=INK_PRIMARY), align="left", height=34,
                line=dict(color=BORDER, width=0.5),
            ),
            cells=dict(
                values=cell_values, fill_color="rgba(0,0,0,0)",
                font=dict(family=FONT_FAMILY, size=13.5, color=INK_SECONDARY), align="left", height=28,
                line=dict(color=BORDER, width=0.5),
            ),
        )
        fig = go.Figure(data=[table])
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=0, b=0),
            height=34 + n_rows * 28 + 10, font=dict(family=FONT_FAMILY),
        )
        return fig


def _add_line(fig: go.Figure, x, y, name: str, color: str, width: float = 2, dash: str | None = None,
              fill: str | None = None, fillcolor: str | None = None, value_format: str = ",.2f") -> None:
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name=name, line=dict(color=color, width=width, dash=dash),
        fill=fill, fillcolor=fillcolor,
        hovertemplate=f"%{{fullData.name}}: %{{y:{value_format}}}<extra></extra>",
    ))


def _key_value_table(rows: list[tuple[str, str]], title: str) -> go.Figure:
    table = go.Table(
        columnwidth=[260, 380],
        header=dict(
            values=[f"<b>{title}</b>", "<b>Value</b>"], fill_color=TABLE_HEADER_FILL,
            font=dict(family=FONT_FAMILY, size=14, color=INK_PRIMARY), align="left", height=34,
            line=dict(color=BORDER, width=0.5),
        ),
        cells=dict(
            values=[[label for label, _ in rows], [value for _, value in rows]],
            fill_color="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, size=13.5, color=[INK_SECONDARY, INK_PRIMARY]),
            align="left", height=28, line=dict(color=BORDER, width=0.5),
        ),
    )
    fig = go.Figure(data=[table])
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=0, b=0),
        height=34 + len(rows) * 28 + 10, font=dict(family=FONT_FAMILY),
    )
    return fig


def _strategy_param_rows(strategy: Strategy) -> list[tuple[str, str]]:
    if not hasattr(strategy, "__dataclass_fields__"):
        return []
    rows = []
    for f in fields(strategy):
        label = f.name.replace("_", " ").title()
        value = getattr(strategy, f.name)
        rows.append((f"Param: {label}", "None" if value is None else str(value)))
    return rows


def _header_card_html(r: BacktestResult) -> str:
    symbols = ", ".join(r.symbols)
    return (
        '<div class="card header-card">'
        f'<div class="header-symbol">{symbols}</div>'
        f'<div class="header-strategy">{r.strategy_name} strategy</div>'
        f'<div class="header-meta">{r.start:%b %d, %Y} – {r.end:%b %d, %Y} '
        f'&nbsp;·&nbsp; {r.resolution.display_name} bars '
        f'&nbsp;·&nbsp; Generated {r.generated_at:%b %d, %Y %H:%M}</div>'
        "</div>"
    )


def _layout_kwargs(**overrides) -> dict:
    # Legends are rendered as custom HTML chips instead (see _legend_row_html) --
    # gives tight icon+label spacing and a rounded-chip look Plotly's native
    # legend box doesn't support. Hover uses Plotly's native "x" mode (a
    # colored dot + label per line, positioned by Plotly itself) -- fast,
    # no custom JS, no double-tooltip conflict with marker hover.
    base = dict(
        font=dict(family=FONT_FAMILY, size=13, color=INK_PRIMARY),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SURFACE,
        margin=dict(l=56, r=24, t=8, b=36),
        height=408,  # +20% over the original 340px
        showlegend=False,
        hovermode="x",
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER,
                         font=dict(family=FONT_FAMILY, size=12, color=INK_PRIMARY)),
    )
    base.update(overrides)
    return base


def _style_axes(fig: go.Figure) -> None:
    fig.update_xaxes(fixedrange=True, showgrid=False, linecolor=AXIS_LINE,
                      showspikes=True, spikemode="across", spikesnap="cursor",
                      spikethickness=1, spikedash="dot", spikecolor=_with_alpha(INK_MUTED, 0.4),
                      tickfont=dict(family=FONT_FAMILY, color=INK_MUTED, size=11))
    fig.update_yaxes(fixedrange=True, gridcolor=GRIDLINE, zerolinecolor=AXIS_LINE,
                      tickfont=dict(family=FONT_FAMILY, color=INK_MUTED, size=11),
                      title_font=dict(family=FONT_FAMILY, color=INK_SECONDARY, size=12))


def _with_alpha(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    red, green, blue = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({red},{green},{blue},{alpha})"


def _trade_summary(t: Trade | None) -> str:
    if t is None:
        return "N/A"
    exit_label = f"{t.exit_date:%Y-%m-%d}" if t.exit_date is not None else "(open)"
    return f"{t.symbol} {t.return_percent:+.1f}% (${t.pnl:,.0f}), {t.entry_date:%Y-%m-%d}→{exit_label}"


def _add_trade_markers(fig: go.Figure, trades: list[Trade], reference_series) -> list[tuple[str, str, str]]:
    """Adds buy/sell marker traces to `fig` and returns the (label, color, kind)
    legend entries for whichever marker types actually occurred."""
    buys = trades
    signal_exits = [t for t in trades if t.exit_reason == "signal"]
    stop_loss_exits = [t for t in trades if t.exit_reason == "stop_loss"]
    legend_items: list[tuple[str, str, str]] = []

    def hover_entry(t: Trade) -> str:
        return f"{t.symbol}<br>{t.entry_explanation}<br>{t.shares:.2f} sh @ ${t.entry_price:.2f}"

    def hover_exit(t: Trade) -> str:
        return f"{t.symbol}<br>{t.exit_explanation}<br>{t.shares:.2f} sh @ ${t.exit_price:.2f}"

    marker_line = dict(width=1, color=SURFACE)
    if buys:
        fig.add_trace(go.Scatter(
            x=[t.entry_date for t in buys],
            y=[reference_series.loc[t.entry_date] for t in buys],
            mode="markers", name="Buy",
            marker=dict(symbol="arrow-up", color=STATUS_GOOD, size=11, line=marker_line),
            hovertext=[hover_entry(t) for t in buys], hoverinfo="text",
        ))
        legend_items.append(("Buy", STATUS_GOOD, "arrow-up"))
    if signal_exits:
        fig.add_trace(go.Scatter(
            x=[t.exit_date for t in signal_exits],
            y=[reference_series.loc[t.exit_date] for t in signal_exits],
            mode="markers", name="Sell (signal)",
            marker=dict(symbol="arrow-down", color=STATUS_SERIOUS, size=11, line=marker_line),
            hovertext=[hover_exit(t) for t in signal_exits], hoverinfo="text",
        ))
        legend_items.append(("Sell (signal)", STATUS_SERIOUS, "arrow-down"))
    if stop_loss_exits:
        fig.add_trace(go.Scatter(
            x=[t.exit_date for t in stop_loss_exits],
            y=[reference_series.loc[t.exit_date] for t in stop_loss_exits],
            mode="markers", name="Sell (stop-loss)",
            marker=dict(symbol="x", color=STATUS_CRITICAL, size=9, line=marker_line),
            hovertext=[hover_exit(t) for t in stop_loss_exits], hoverinfo="text",
        ))
        legend_items.append(("Sell (stop-loss)", STATUS_CRITICAL, "x"))
    return legend_items


def _legend_row_html(items: list[tuple[str, str, str]]) -> str:
    chips = []
    for label, color, kind in items:
        if kind == "line":
            swatch = f'<span class="legend-swatch" style="background:{color}"></span>'
        else:
            glyph = _MARKER_GLYPHS.get(kind, "●")
            swatch = f'<span class="legend-glyph" style="color:{color}">{glyph}</span>'
        chips.append(f'<span class="legend-chip">{swatch}{label}</span>')
    return f'<div class="legend-row">{"".join(chips)}</div>'
