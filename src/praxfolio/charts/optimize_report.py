from __future__ import annotations

import webbrowser
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.offline as pyo

from praxfolio.backtest import SweepResult

from .equity import (
    _CHART_CONFIG,
    FONT_FAMILY,
    LIGHT_THEME,
    DARK_THEME,
    Theme,
    _layout_kwargs,
    _style_axes,
    _theme_css_block,
)

_METRIC_LABELS = {
    "sharpe": "Sharpe",
    "total_return": "Total Return",
    "cagr": "CAGR",
    "max_drawdown": "Max Drawdown",
    "calmar": "Calmar",
    "num_trades": "Trades",
    "win_rate_percent": "Win Rate",
}


def _fmt_metric(field: str, value) -> str:
    if field in ("total_return", "cagr", "max_drawdown"):
        return f"{value:+.2%}" if value == value else "N/A"  # value==value is a NaN check
    if field in ("sharpe", "calmar"):
        return f"{value:.2f}" if value == value else "N/A"
    if field == "win_rate_percent":
        return f"{value:.1f}%"
    return str(value)


def _fmt_param(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _grid_figure(theme: Theme, param_names: list[str], swept: dict[str, list], rows: list[SweepResult],
                  objective: str) -> go.Figure:
    """Exactly 2 swept params -> a heatmap (objective as color, one axis per
    param); exactly 1 -> a line chart (objective vs. that param). Building
    both from the same `rows` -- the grid runner's actual output -- rather
    than recomputing anything, so this can never disagree with the table."""
    if len(param_names) == 2:
        a_name, b_name = param_names
        a_values, b_values = swept[a_name], swept[b_name]
        lookup = {(r.params[a_name], r.params[b_name]): getattr(r, objective) for r in rows}
        z = [[lookup[(a, b)] for b in b_values] for a in a_values]
        fig = go.Figure(go.Heatmap(
            x=[_fmt_param(v) for v in b_values], y=[_fmt_param(v) for v in a_values], z=z,
            colorscale=[[0, theme.status_critical], [0.5, theme.status_serious], [1, theme.status_good]],
            hovertemplate=f"{b_name}=%{{x}}<br>{a_name}=%{{y}}<br>{_METRIC_LABELS[objective]}=%{{z:.3f}}<extra></extra>",
            colorbar=dict(tickfont=dict(family=FONT_FAMILY, color=theme.ink_muted, size=11), outlinewidth=0),
        ))
        fig.update_layout(**_layout_kwargs(theme, xaxis_title=b_name, yaxis_title=a_name, height=460))
        _style_axes(fig, theme)
        fig.update_xaxes(type="category")
        fig.update_yaxes(type="category")
        return fig

    # len(param_names) == 1
    (name,) = param_names
    values = swept[name]
    lookup = {r.params[name]: getattr(r, objective) for r in rows}
    y = [lookup[v] for v in values]
    fig = go.Figure(go.Scatter(
        x=[_fmt_param(v) for v in values], y=y, mode="lines+markers",
        line=dict(color=theme.categorical[0], width=2), marker=dict(size=7),
        hovertemplate=f"{name}=%{{x}}<br>{_METRIC_LABELS[objective]}=%{{y:.3f}}<extra></extra>",
    ))
    fig.update_layout(**_layout_kwargs(theme, xaxis_title=name, yaxis_title=_METRIC_LABELS[objective], height=380))
    _style_axes(fig, theme)
    fig.update_xaxes(type="category")
    return fig


def _table_html(param_names: list[str], rows: list[SweepResult]) -> str:
    metric_fields = ["sharpe", "total_return", "cagr", "max_drawdown", "calmar", "num_trades", "win_rate_percent"]
    headers = "".join(f"<th>{p}</th>" for p in param_names) + "".join(
        f"<th>{_METRIC_LABELS[f]}</th>" for f in metric_fields
    )
    body_rows = []
    for i, row in enumerate(rows):
        cells = "".join(f"<td>{_fmt_param(row.params[p])}</td>" for p in param_names)
        cells += "".join(f"<td>{_fmt_metric(f, getattr(row, f))}</td>" for f in metric_fields)
        cls = ' class="qc-opt-best"' if i == 0 else ""
        body_rows.append(f"<tr{cls}>{cells}</tr>")
    return f'<table class="qc-opt-table"><thead><tr>{headers}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>'


_PAGE_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
{theme_css}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 32px 16px 64px;
    background: var(--page-bg);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    color: var(--ink-primary);
    display: flex;
    flex-direction: column;
    align-items: center;
    /* See equity.py's identical pattern: every chart below has already been
       drawn once in Plotly's baked-in light colors by the time the theme
       script (at the bottom of body) corrects it -- hidden until then so
       that never becomes visible on a dark-mode load. */
    visibility: hidden;
  }}
  html.qc-ready body {{ visibility: visible; }}
  .card {{
    width: 100%;
    max-width: 1100px;
    background: var(--surface);
    border-radius: 20px;
    border: 1px solid var(--wash-2);
    box-shadow: var(--shadow);
    padding: 24px 28px;
    margin-bottom: 20px;
  }}
  .qc-opt-title {{ font-size: 22px; font-weight: 700; margin: 0 0 4px; }}
  .qc-opt-sub {{ font-size: 13px; color: var(--ink-muted); margin: 0 0 14px; }}
  .qc-opt-pill {{
    display: inline-flex; align-items: center; gap: 4px;
    border: 1px solid var(--wash-4); border-radius: 999px;
    padding: 5px 12px; margin: 0 8px 8px 0;
    font-size: 12.5px; color: var(--ink-secondary); background: var(--wash-1);
  }}
  .qc-opt-pill b {{ color: var(--ink-primary); }}
  .card-title {{ font-size: 16px; font-weight: 700; color: var(--ink-secondary); margin: 0 0 12px; }}
  .qc-opt-table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
  .qc-opt-table th, .qc-opt-table td {{
    padding: 7px 12px; text-align: right; border-bottom: 1px solid var(--wash-2); white-space: nowrap;
  }}
  .qc-opt-table th {{ color: var(--ink-muted); font-weight: 600; font-size: 11.5px;
                       text-transform: uppercase; letter-spacing: 0.02em; }}
  .qc-opt-table th:first-child, .qc-opt-table td:first-child {{ text-align: left; }}
  .qc-opt-table tbody tr:hover {{ background: var(--wash-1); }}
  .qc-opt-table tr.qc-opt-best {{ background: var(--status-good-wash); font-weight: 700; }}
  .qc-opt-table-wrap {{ overflow-x: auto; border-radius: 8px; border: 1.5px solid var(--wash-6); }}
</style>
</head>
<body>
<script>{plotlyjs}</script>
<div class="card">
  <div class="qc-opt-title">{heading}</div>
  <div class="qc-opt-sub">{subheading}</div>
  {pills}
</div>
{chart_card}
<div class="card">
  <div class="card-title">All Combinations (sorted by {objective_label})</div>
  <div class="qc-opt-table-wrap">{table}</div>
</div>
<script>window.QC_THEME_DATA = {theme_data};</script>
<script>{theme_script}</script>
</body>
</html>
"""

# Trimmed down from equity.py's _INTERACTION_SCRIPT to just the appearance
# piece -- this report has one static chart and a plain HTML table, neither
# of which needs the tooltip/crosshair/press-and-hold machinery that exists
# there. Shares the same localStorage key on purpose: a "dark" choice made
# on a backtest report carries over here automatically if opened in the
# same browser.
_THEME_SCRIPT = r"""
(function () {
  var THEME_KEY = "qc-appearance";
  function storedAppearance() {
    try { return window.localStorage.getItem(THEME_KEY) || "system"; } catch (e) { return "system"; }
  }
  function systemPrefersDark() {
    return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
  }
  function resolveTheme(appearance) {
    if (appearance === "dark" || appearance === "light") return appearance;
    return systemPrefersDark() ? "dark" : "light";
  }
  function applyChartsForTheme(theme) {
    var byId = window.QC_THEME_DATA && window.QC_THEME_DATA[theme];
    if (!byId) return;
    Object.keys(byId).forEach(function (divId) {
      var gd = document.getElementById(divId);
      if (!gd) return;
      Plotly.react(gd, byId[divId].data, byId[divId].layout);
    });
  }
  function applyAppearance(appearance) {
    var theme = resolveTheme(appearance);
    document.documentElement.setAttribute("data-theme", theme);
    applyChartsForTheme(theme);
    document.documentElement.classList.add("qc-ready");
  }
  applyAppearance(storedAppearance());
  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () {
      if (storedAppearance() === "system") applyAppearance("system");
    });
  }
})();
"""


def render_optimize_report(
    path: Path,
    *,
    strategy_name: str,
    symbols: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    swept: dict[str, list],
    fixed_summary: list[tuple[str, str]],
    objective: str,
    rows: list[SweepResult],
    open_browser: bool = False,
) -> Path:
    param_names = list(swept.keys())

    pills = "".join(
        f'<span class="qc-opt-pill">{name}: <b>{", ".join(_fmt_param(v) for v in values)}</b></span>'
        for name, values in swept.items()
    )
    pills += "".join(f'<span class="qc-opt-pill">{name}: <b>{value}</b></span>' for name, value in fixed_summary)

    chart_card = ""
    theme_json = {"light": {}, "dark": {}}
    if 1 <= len(param_names) <= 2:
        div_id = "qc-opt-heatmap"
        light_fig = _grid_figure(LIGHT_THEME, param_names, swept, rows, objective)
        dark_fig = _grid_figure(DARK_THEME, param_names, swept, rows, objective)
        frag = light_fig.to_html(full_html=False, include_plotlyjs=False, config=_CHART_CONFIG, div_id=div_id)
        theme_json["light"][div_id] = light_fig.to_json()
        theme_json["dark"][div_id] = dark_fig.to_json()
        chart_title = (
            f"{_METRIC_LABELS[objective]} across {param_names[0]} × {param_names[1]}"
            if len(param_names) == 2
            else f"{_METRIC_LABELS[objective]} across {param_names[0]}"
        )
        chart_card = f'<div class="card"><div class="card-title">{chart_title}</div>{frag}</div>'

    theme_data_js = (
        "{" + ",".join(
            '"' + theme_name + '":{' + ",".join(f'"{k}":{v}' for k, v in by_id.items()) + "}"
            for theme_name, by_id in theme_json.items()
        ) + "}"
    )

    grid_size = 1
    for values in swept.values():
        grid_size *= len(values)

    html_doc = _PAGE_TEMPLATE.format(
        title=f"Optimize — {strategy_name} {' '.join(symbols)}",
        theme_css=_theme_css_block(),
        plotlyjs=pyo.get_plotlyjs(),
        heading=f"Parameter Optimization — {strategy_name}",
        subheading=(
            f"{', '.join(symbols)} · {start:%Y-%m-%d} to {end:%Y-%m-%d} · "
            f"{grid_size} combinations · ranked by {_METRIC_LABELS[objective]}"
        ),
        pills=pills,
        chart_card=chart_card,
        objective_label=_METRIC_LABELS[objective],
        table=_table_html(param_names, rows),
        theme_data=theme_data_js,
        theme_script=_THEME_SCRIPT,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_doc)
    if open_browser:
        webbrowser.open(path.resolve().as_uri())
    return path
