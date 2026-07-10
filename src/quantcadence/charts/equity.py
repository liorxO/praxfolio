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
# Just an initial guess for the table figure's height, assuming uniform 28px
# rows -- _INTERACTION_SCRIPT's fitTableHeight() measures the real rendered
# content afterward and corrects for any row tall enough to have wrapped
# text, which this constant alone can't account for (see that function for
# why a fixed padding constant doesn't work: too little doesn't clear
# .table-wrap's 14px border-radius, too much leaves a visible gap on tables
# with little/no wrapping).
TABLE_BOTTOM_PAD = 14
CATEGORICAL = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
STATUS_GOOD = "#0ca30c"
STATUS_SERIOUS = "#ec835a"
STATUS_CRITICAL = "#d03b3b"


def _with_alpha(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    red, green, blue = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({red},{green},{blue},{alpha})"


# Crosshair color at rest vs. while the mouse is held down (see _INTERACTION_SCRIPT).
SPIKE_FAINT = _with_alpha(INK_MUTED, 0.15)
SPIKE_PRESSED = _with_alpha(INK_MUTED, 0.7)

# Tooltip background: "30% transparent" per request, i.e. 70% opaque.
TOOLTIP_BG = _with_alpha(SURFACE, 0.7)

_MARKER_GLYPHS = {"arrow-up": "▲", "arrow-down": "▼", "x": "✕"}

# No modebar / no drag-zoom / no scroll-zoom -- revisit later per request.
_CHART_CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "responsive": True}

# Price-chart-only zoom controls (see dragmode="pan" in _price_figure and the
# zoomAction wiring in _INTERACTION_SCRIPT).
_ZOOM_CONTROLS_HTML = (
    '<div class="qc-zoom-controls">'
    '<span class="qc-zoom-btn" data-zoom-action="in" title="Zoom in">+</span>'
    '<span class="qc-zoom-btn" data-zoom-action="out" title="Zoom out">−</span>'
    '<span class="qc-zoom-btn" data-zoom-action="reset" title="Reset zoom">Reset</span>'
    "</div>"
)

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
  .qc-chart-card {{
    /* Safari can otherwise start a native text/element-selection drag on
       press-and-move over the chart's SVG content, which swallows the press
       before our own pointerdown handler's state ever gets a chance to show. */
    user-select: none;
    -webkit-user-select: none;
  }}
  .card-title {{
    font-size: 16px;
    font-weight: 700;
    color: #52514e;
    letter-spacing: 0.01em;
    margin-bottom: 10px;
  }}
  .qc-card-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  .qc-zoom-controls {{
    display: flex;
    gap: 6px;
    margin-bottom: 10px;
  }}
  .qc-zoom-btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 28px;
    height: 28px;
    padding: 0 10px;
    background: rgba(11,11,11,0.04);
    border: 1px solid rgba(11,11,11,0.08);
    border-radius: 999px;
    font-size: 13px;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    color: #52514e;
    cursor: pointer;
    user-select: none;
  }}
  .qc-zoom-btn:hover {{ background: rgba(11,11,11,0.08); }}
  .qc-zoom-btn:active {{ background: rgba(11,11,11,0.14); }}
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
  .qc-tooltip {{
    position: fixed;
    z-index: 9999;
    pointer-events: none;
    display: none;
    background: {tooltip_bg};
    border: 1px solid rgba(11,11,11,0.10);
    border-radius: 10px;
    padding: 8px 12px;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 12.5px;
    color: #0b0b0b;
    box-shadow: 0 4px 16px rgba(11,11,11,0.14);
    line-height: 1.6;
    white-space: nowrap;
  }}
  .qc-tooltip-date {{
    font-weight: 700;
    font-size: 12px;
    color: #52514e;
    margin-bottom: 5px;
    padding-bottom: 5px;
    border-bottom: 1px solid rgba(11,11,11,0.10);
  }}
  .qc-tooltip-row {{
    display: flex;
    gap: 7px;
    align-items: flex-start;
  }}
  .qc-tooltip-row + .qc-tooltip-row {{ margin-top: 3px; }}
  .qc-tooltip-swatch {{
    width: 9px;
    height: 9px;
    border-radius: 2px;
    flex: none;
    margin-top: 4px;
  }}
  .qc-tooltip-dot {{
    flex: none;
    line-height: 1.5;
  }}
  .qc-crosshair {{
    position: fixed;
    z-index: 9998;
    pointer-events: none;
    display: none;
    width: 0;
    border-left-width: 1.5px;
    border-left-style: dashed;
  }}
</style>
</head>
<body>
<script>{plotlyjs}</script>
{cards}
<div class="qc-tooltip" id="qc-tooltip"></div>
<div class="qc-crosshair" id="qc-crosshair"></div>
<script>{interaction_script}</script>
</body>
</html>
"""


# Runs once per chart card after Plotly has already rendered it (this script tag
# sits after {cards} in the page, so every Plotly.newPlot call above it has already
# executed).
#
# Everything here is driven by raw DOM Pointer Events, not Plotly's hover
# system. That's deliberate, not just a style choice -- Plotly's own
# plotly_hover stops firing entirely once a mouse button is held (apparently
# assuming a drag-to-zoom is starting), and mousedown separately fires a stray
# native mouseleave on the plot div even with dragmode disabled. Both were
# discovered while building this feature: relying on plotly_hover meant the
# tooltip content never updated while dragging, and treating mouseleave as
# "pointer left" meant the tooltip vanished the instant you pressed down. So
# instead: pointermove is tracked on the window, "inside the chart" is decided
# by our own getBoundingClientRect() check, and the hovered value is found by
# converting the cursor's pixel x to a data x via Plotly's axis.p2d() and then
# nearest-index lookup directly against gd.data -- no plotly_hover/unhover, no
# Plotly.restyle/relayout in the pointermove path (an earlier version called
# restyle on every hover tick and was laggy, and separately double-displayed
# alongside native marker hover; see the EquityChart docstring). Pointer
# Events specifically (not mouse events) plus preventDefault on pointerdown
# also sidestep a Safari quirk where press-and-move over chart SVG content
# could start a native text/element-selection drag that swallowed the press.
#
# All traces use hoverinfo="none" so Plotly's own hover box never renders (it
# would otherwise still fire independently of any of this). Two custom overlays
# replace it: #qc-crosshair (always visible while the cursor is over a chart,
# faint at rest, opaque while showing info) and #qc-tooltip (one merged
# bubble). Both overlays are shared by every chart card on the page, so a
# single window-level pointermove listener figures out which chart (if any)
# the cursor is over and renders for that one only -- letting each chart
# decide independently caused whichever chart's own listener happened to run
# last to always win, blanking the shared elements for every other chart.
#
# One more decode step in computeRows: Plotly stores a trace's numeric arrays
# (like the y values, once they come from a pandas Series) as a compact
# {dtype, bdata} base64 blob rather than a plain JS array -- trace.y[i] is
# silently undefined until that's decoded back into a typed array.
_INTERACTION_SCRIPT = r"""
(function () {
  var tooltip = document.getElementById("qc-tooltip");
  var crosshair = document.getElementById("qc-crosshair");
  var SPIKE_FAINT = "__SPIKE_FAINT__";
  var SPIKE_PRESSED = "__SPIKE_PRESSED__";

  function fmtValue(value, spec) {
    if (value === null || value === undefined || isNaN(value)) return "N/A";
    if (spec === ".2%") return (value * 100).toFixed(2) + "%";
    var fixed = Number(value).toFixed(2);
    var parts = fixed.split(".");
    parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    return parts.join(".");
  }

  function toMs(v) {
    if (v instanceof Date) return v.getTime();
    if (typeof v === "number") return v;
    return Date.parse(v);
  }

  // Plotly encodes numeric arrays (like a trace's y values) as a compact
  // {dtype, bdata} base64 blob rather than a plain JS array once they come
  // from a pandas Series -- trace.y[i] is silently undefined until decoded.
  var TYPED_ARRAY_CTORS = {
    f8: Float64Array, f4: Float32Array, i1: Int8Array, u1: Uint8Array,
    i2: Int16Array, u2: Uint16Array, i4: Int32Array, u4: Uint32Array,
  };
  function decodeArray(value) {
    if (Array.isArray(value)) return value;
    if (value && typeof value.bdata === "string") {
      var binary = atob(value.bdata);
      var buf = new ArrayBuffer(binary.length);
      var view = new Uint8Array(buf);
      for (var i = 0; i < binary.length; i++) view[i] = binary.charCodeAt(i);
      var Ctor = TYPED_ARRAY_CTORS[value.dtype] || Float64Array;
      return new Ctor(buf);
    }
    return [];
  }

  function xMsCache(trace) {
    if (!trace.__qcXms) {
      var xs = decodeArray(trace.x);
      trace.__qcXms = Array.prototype.map.call(xs, toMs);
    }
    return trace.__qcXms;
  }

  function yCache(trace) {
    if (!trace.__qcY) trace.__qcY = decodeArray(trace.y);
    return trace.__qcY;
  }

  function nearestIndex(xsMs, targetMs) {
    var lo = 0, hi = xsMs.length - 1;
    while (lo < hi) {
      var mid = (lo + hi) >> 1;
      if (xsMs[mid] < targetMs) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && Math.abs(xsMs[lo - 1] - targetMs) <= Math.abs(xsMs[lo] - targetMs)) return lo - 1;
    return lo;
  }

  var MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  function fmtDate(ms) {
    var d = new Date(ms);
    return MONTH_NAMES[d.getUTCMonth()] + " " + d.getUTCDate() + ", " + d.getUTCFullYear();
  }

  function computeRows(gd, clientX) {
    var fullLayout = gd._fullLayout;
    var xa = fullLayout.xaxis;
    var rect = gd.getBoundingClientRect();
    var plotPx = clientX - rect.left - fullLayout._size.l;
    var targetMs = toMs(xa.p2d(plotPx));
    var rows = [];
    var dateMs = null;
    gd.data.forEach(function (trace) {
      if (!trace.x || !trace.x.length) return;
      var xsMs = xMsCache(trace);
      var idx = nearestIndex(xsMs, targetMs);
      if (dateMs === null) dateMs = xsMs[idx];
      if (trace.mode === "markers") {
        var distPx = Math.abs(xa.d2p(trace.x[idx]) - plotPx);
        if (distPx > 20) return;
        rows.push({
          marker: true,
          color: (trace.marker && trace.marker.color) || "#898781",
          text: (trace.hovertext && trace.hovertext[idx]) || "",
        });
      } else {
        rows.push({
          marker: false,
          color: (trace.line && trace.line.color) || "#898781",
          name: trace.name,
          value: yCache(trace)[idx],
          format: trace.meta,
        });
      }
    });
    return { rows: rows, dateMs: dateMs };
  }

  function buildRows(result) {
    var html = "";
    if (result.dateMs !== null) {
      html += '<div class="qc-tooltip-date">' + fmtDate(result.dateMs) + "</div>";
    }
    result.rows.forEach(function (r) {
      if (r.marker) {
        html += '<div class="qc-tooltip-row"><span class="qc-tooltip-dot" style="color:' + r.color +
          ';">●</span><span>' + r.text + "</span></div>";
      } else {
        html += '<div class="qc-tooltip-row"><span class="qc-tooltip-swatch" style="background:' + r.color +
          ';"></span><span>' + (r.name || "") + ": <b>" + fmtValue(r.value, r.format) + "</b></span></div>";
      }
    });
    return html;
  }

  // All charts share one tooltip/crosshair pair, so exactly one coordinator
  // decides which chart (if any) owns them on a given mousemove -- letting
  // each chart's own listener independently show/hide the shared elements
  // caused whichever chart's listener ran last to always win, hiding the
  // tooltip for every chart but the last one on the page.
  var charts = [];

  function hideOverlays() {
    tooltip.style.display = "none";
    crosshair.style.display = "none";
  }

  // Only meaningful for the Price chart (mode="hover"): once its visible
  // x-range is narrower than the range captured at load (i.e. actually
  // zoomed in, not just panned), info shows on plain hover; at the default/
  // reset view it needs a press like every other chart, since press-and-drag
  // there is doing double duty as Plotly's native pan.
  function isZoomed(entry) {
    if (!entry.fullRangeMs) return false;
    var range = entry.gd._fullLayout.xaxis.range;
    var curWidth = toMs(range[1]) - toMs(range[0]);
    var fullWidth = entry.fullRangeMs[1] - entry.fullRangeMs[0];
    return curWidth < fullWidth * 0.999;
  }

  function render(entry, clientX, clientY) {
    var showInfo = entry.pressed || (entry.mode === "hover" && isZoomed(entry));
    var rect = entry.gd.getBoundingClientRect();
    crosshair.style.left = clientX + "px";
    crosshair.style.top = rect.top + "px";
    crosshair.style.height = rect.height + "px";
    crosshair.style.borderLeftColor = showInfo ? SPIKE_PRESSED : SPIKE_FAINT;
    crosshair.style.display = "block";

    if (!showInfo) {
      tooltip.style.display = "none";
      return;
    }
    var result = computeRows(entry.gd, clientX);
    if (!result.rows.length) {
      tooltip.style.display = "none";
      return;
    }
    tooltip.innerHTML = buildRows(result);
    // position:fixed wants viewport-relative coordinates (clientX/Y), not
    // page-relative (pageX/Y) -- using pageX/Y here previously meant the
    // tooltip landed further and further off from the cursor the more the
    // page was scrolled before the interaction even started.
    tooltip.style.left = clientX + 16 + "px";
    tooltip.style.top = clientY - 12 + "px";
    tooltip.style.display = "block";
  }

  function entryAt(clientX, clientY) {
    for (var i = 0; i < charts.length; i++) {
      var r = charts[i].gd.getBoundingClientRect();
      if (clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom) {
        return charts[i];
      }
    }
    return null;
  }

  // TradingView-style axis scaling (Price chart only): press-and-drag on the
  // y-axis tick-label margin zooms just Y (up = fewer values shown = zoomed
  // in, down = more values = zoomed out); the x-axis label margin below the
  // plot does the same for X. This is NOT a native Plotly feature -- dragging
  // there does nothing on its own (confirmed empirically) -- so it's built
  // from a manual Plotly.relayout per pointermove tick while the drag is
  // active, entirely independent of fixedrange.
  function axisZone(gd, clientX, clientY) {
    var rect = gd.getBoundingClientRect();
    var fl = gd._fullLayout;
    var plotLeft = rect.left + fl._size.l;
    var plotRight = plotLeft + fl._size.w;
    var plotTop = rect.top + fl._size.t;
    var plotBottom = plotTop + fl._size.h;
    if (clientY >= plotTop && clientY <= plotBottom && clientX < plotLeft) return "y";
    if (clientX >= plotLeft && clientX <= plotRight && clientY > plotBottom) return "x";
    return null;
  }

  function updateAxisDrag(gd, drag, clientX, clientY) {
    var isY = drag.axis === "y";
    var deltaPx = isY ? (clientY - drag.startY) : (clientX - drag.startX);
    // Drag up zooms Y in, drag down zooms Y out; drag left zooms X in, right
    // zooms X out -- matches TradingView's axis-drag convention.
    var factor = Math.pow(1.006, isY ? deltaPx : -deltaPx);
    var lo = drag.startRange[0], hi = drag.startRange[1];
    var center = (lo + hi) / 2;
    var halfWidth = (hi - lo) / 2 * factor;
    var minHalf = isY ? 0.01 : 12 * 60 * 60 * 1000;
    if (halfWidth < minHalf) halfWidth = minHalf;
    var newLo = center - halfWidth, newHi = center + halfWidth;
    if (isY) {
      Plotly.relayout(gd, { "yaxis.range": [newLo, newHi] });
    } else {
      Plotly.relayout(gd, { "xaxis.range": [new Date(newLo).toISOString(), new Date(newHi).toISOString()] });
    }
  }

  // Auto-fits Y to whatever's actually visible in the current x-range (Price
  // chart only) -- otherwise panning/zooming x can leave the view showing a
  // sliver of a much taller full-range y-scale. Only triggers when x itself
  // changed (guarded per entry below), so it never fights a deliberate
  // y-axis-margin drag, which only ever touches yaxis.range.
  function fitYToVisibleX(gd) {
    var xa = gd._fullLayout.xaxis;
    var lo = toMs(xa.range[0]), hi = toMs(xa.range[1]);
    var minY = Infinity, maxY = -Infinity;
    gd.data.forEach(function (trace) {
      if (trace.mode === "markers" || !trace.x || !trace.x.length) return;
      var xsMs = xMsCache(trace);
      var ys = yCache(trace);
      for (var i = 0; i < xsMs.length; i++) {
        if (xsMs[i] < lo || xsMs[i] > hi) continue;
        var y = ys[i];
        if (y === null || y === undefined || isNaN(y)) continue;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    });
    if (!isFinite(minY) || !isFinite(maxY)) return;
    var pad = (maxY - minY) * 0.08 || Math.abs(maxY) * 0.05 || 1;
    Plotly.relayout(gd, { "yaxis.range": [minY - pad, maxY + pad] });
  }

  function attach(gd) {
    if (!gd || gd.__qcInteractionAttached) return;
    gd.__qcInteractionAttached = true;
    var card = gd.closest(".qc-chart-card");
    var mode = (card && card.getAttribute("data-qc-mode")) || "press";
    var range = gd._fullLayout.xaxis.range;
    var entry = {
      gd: gd, pressed: false, mode: mode, fullRangeMs: [toMs(range[0]), toMs(range[1])],
      axisDrag: null, lastXRangeMs: [toMs(range[0]), toMs(range[1])], updatingY: false,
    };
    charts.push(entry);

    // Pointer Events (not mousedown/mouseup) -- Safari in particular can
    // otherwise start its own native text/element-selection drag on
    // press-and-move over chart SVG content, which swallows the press before
    // our own state ever updates; user-select:none (see .qc-chart-card CSS)
    // handles that here instead of preventDefault(), because canceling
    // pointerdown suppresses the browser's compatibility mousedown event per
    // spec -- and Plotly's own dragmode="pan" (Price chart only) is built on
    // that legacy mousedown, so calling preventDefault() here broke panning.
    gd.addEventListener("pointerdown", function (e) {
      if (entry.mode === "hover") {
        var zone = axisZone(gd, e.clientX, e.clientY);
        if (zone) {
          var axisRange = gd._fullLayout[zone + "axis"].range;
          entry.axisDrag = {
            axis: zone, startX: e.clientX, startY: e.clientY,
            startRange: zone === "x" ? [toMs(axisRange[0]), toMs(axisRange[1])] : [axisRange[0], axisRange[1]],
          };
          return;
        }
      }
      entry.pressed = true;
      render(entry, e.clientX, e.clientY);
    });
    window.addEventListener("pointerup", function (e) {
      if (entry.axisDrag) {
        entry.axisDrag = null;
        return;
      }
      if (!entry.pressed) return;
      entry.pressed = false;
      if (entryAt(e.clientX, e.clientY) === entry) render(entry, e.clientX, e.clientY);
    });

    if (mode === "hover") {
      gd.on("plotly_relayout", function () {
        if (entry.updatingY) return;
        var xa = gd._fullLayout.xaxis;
        var curXMs = [toMs(xa.range[0]), toMs(xa.range[1])];
        if (curXMs[0] === entry.lastXRangeMs[0] && curXMs[1] === entry.lastXRangeMs[1]) return;
        entry.lastXRangeMs = curXMs;
        entry.updatingY = true;
        fitYToVisibleX(gd);
        setTimeout(function () { entry.updatingY = false; }, 0);
      });
    }
  }

  window.addEventListener("pointermove", function (e) {
    var dragging = null;
    for (var i = 0; i < charts.length; i++) {
      if (charts[i].axisDrag) { dragging = charts[i]; break; }
    }
    if (dragging) {
      updateAxisDrag(dragging.gd, dragging.axisDrag, e.clientX, e.clientY);
      return;
    }

    var entry = entryAt(e.clientX, e.clientY);
    if (!entry) {
      hideOverlays();
      return;
    }
    if (entry.mode === "hover") {
      var zone = axisZone(entry.gd, e.clientX, e.clientY);
      if (zone) {
        entry.gd.style.cursor = zone === "y" ? "ns-resize" : "ew-resize";
        hideOverlays();
        return;
      }
      entry.gd.style.cursor = "";
    }
    render(entry, e.clientX, e.clientY);
  });

  // Scrolling moves the charts under a position:fixed overlay that isn't
  // re-rendering (no pointermove happened) -- rather than track scroll
  // offsets just to keep it glued to a bar that's no longer under the
  // cursor, hide both immediately; the next pointermove redraws correctly.
  window.addEventListener("scroll", hideOverlays, true);

  document.querySelectorAll(".qc-chart-card .plotly-graph-div").forEach(attach);

  // Zoom +/-/reset buttons (Price chart only, see _ZOOM_CONTROLS_HTML). Reset
  // hands the range back to Plotly's own autorange rather than a remembered
  // bound, so it's correct even though nothing here tracks the original range.
  function zoomAction(gd, action) {
    if (action === "reset") {
      Plotly.relayout(gd, { "xaxis.autorange": true, "yaxis.autorange": true });
      return;
    }
    var range = gd._fullLayout.xaxis.range;
    var lo = toMs(range[0]), hi = toMs(range[1]);
    var center = (lo + hi) / 2;
    var halfWidth = (hi - lo) / 2 * (action === "in" ? 0.7 : 1 / 0.7);
    var minHalfWidth = 12 * 60 * 60 * 1000;
    if (halfWidth < minHalfWidth) halfWidth = minHalfWidth;
    Plotly.relayout(gd, {
      "xaxis.range": [new Date(center - halfWidth).toISOString(), new Date(center + halfWidth).toISOString()],
    });
  }

  document.querySelectorAll(".qc-zoom-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var card = btn.closest(".qc-chart-card");
      var gd = card && card.querySelector(".plotly-graph-div");
      if (gd) zoomAction(gd, btn.getAttribute("data-zoom-action"));
    });
  });

  // Table cards (Configuration/Statistics) declare a height assuming every
  // row is exactly 28px, but Plotly expands any row whose cell text wraps
  // (e.g. a long "Worst Trade" summary) past that -- so the declared figure
  // height can undershoot the real content, landing the last row's
  // hard-cornered cell rect inside .table-wrap's 14px rounded corner and
  // showing a straight edge through the curve. A fixed padding constant
  // either doesn't clear it (short) or leaves a visible gap on tables with
  // little/no wrapping (long, since it's added even when nothing wrapped) --
  // so instead this measures the actual rendered bottom of the last cell
  // (getBoundingClientRect reports its true position even when it overflows
  // the SVG's own nominal height) and resizes the figure to fit it plus a
  // small fixed margin, correct regardless of how much any table's content
  // happens to wrap.
  function fitTableHeight(gd) {
    var svg = gd.querySelector("svg.main-svg");
    if (!svg) return;
    var svgTop = svg.getBoundingClientRect().top;
    var maxBottom = 0;
    svg.querySelectorAll(".cell-rect").forEach(function (r) {
      var bottom = r.getBoundingClientRect().bottom - svgTop;
      if (bottom > maxBottom) maxBottom = bottom;
    });
    if (maxBottom <= 0) return;
    var newHeight = Math.ceil(maxBottom) + 20;
    var wrap = gd.closest(".table-wrap");
    // .table-wrap has no explicit height in its own CSS (it's meant to
    // auto-size to fit gd), but its computed height stays stuck at whatever
    // it first measured even after gd (and every one of gd's own internal
    // containers) genuinely grows taller via relayout -- so it's set
    // directly here rather than trusted to follow gd's new size on its own.
    Plotly.relayout(gd, { height: newHeight }).then(function () {
      gd.style.height = newHeight + "px";
      if (wrap) wrap.style.height = newHeight + "px";
    });
  }

  document.querySelectorAll(".table-wrap .plotly-graph-div").forEach(fitTableHeight);
})();
""".replace("__SPIKE_FAINT__", SPIKE_FAINT).replace("__SPIKE_PRESSED__", SPIKE_PRESSED)


class EquityChart:
    """Backtest report as a stack of independently-styled cards: a hero
    header, price+indicator panel, equity curve, drawdown, and (below the
    graphs, per design) configuration and statistics tables. Each panel is
    its own Plotly figure -- gives every graph its own legend and lets each
    card get a clean rounded border, rather than fighting one shared
    multi-row figure. Hover/crosshair is fully custom, driven by raw DOM
    Pointer Events rather than Plotly's own hover pipeline -- see
    _INTERACTION_SCRIPT for why (Plotly's hover events go quiet during a held
    mouse button, which breaks a press-and-drag tooltip). The crosshair line
    tracks the cursor whenever it's over a chart, faint at rest and opaque
    while showing info. Equity/Drawdown show the merged tooltip bubble only
    while a button is held (press-and-hold), since they have no drag gesture
    of their own to conflict with. The Price chart also supports press-and-
    hold, but additionally shows the bubble on plain hover once its x-range is
    actually zoomed in (dragmode="pan" is only enabled there, for the zoom
    +/-/reset buttons and drag-to-pan -- see _price_figure) -- at its default,
    fully-zoomed-out view a press is still required, same as the other two.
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
            is_price = label == "Price"
            mode_attr = ' data-qc-mode="hover"' if is_price else ""
            header = (
                f'<div class="qc-card-header"><div class="card-title">{label}</div>{_ZOOM_CONTROLS_HTML}</div>'
                if is_price
                else f'<div class="card-title">{label}</div>'
            )
            cards.append(f'<div class="card qc-chart-card"{mode_attr}>{header}{legend_html}{frag}</div>')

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
            interaction_script=_INTERACTION_SCRIPT,
            tooltip_bg=TOOLTIP_BG,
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
        # dragmode="pan": press-and-drag shifts the visible x-range and simply
        # leaves it there on release (Plotly's native pan already does exactly
        # the "stays as it is" behavior asked for) -- the zoom +/-/reset buttons
        # are wired up in _INTERACTION_SCRIPT via _ZOOM_CONTROLS_HTML.
        fig.update_layout(**_layout_kwargs(yaxis_title="Price ($)", dragmode="pan"))
        # y stays fixedrange=True: Plotly has no real "drag the axis margin to
        # zoom just that axis" feature built in (confirmed empirically -- it
        # doesn't do anything on its own), so that gesture and the Y auto-fit
        # are both fully custom in _INTERACTION_SCRIPT, driven by manual
        # Plotly.relayout calls that don't need y unfixed to work. Leaving y
        # fixed here just keeps Plotly's own dragmode="pan" from also (badly)
        # 2D-panning y during a main-area drag.
        _style_axes(fig, x_fixedrange=False)
        return fig, legend_items

    def _equity_figure(self) -> tuple[go.Figure, list[tuple[str, str, str]]]:
        r = self.result
        fig = go.Figure()
        strategy_label = _strategy_label(r)
        legend_items: list[tuple[str, str, str]] = [(strategy_label, CATEGORICAL[0], "line")]
        _add_line(fig, r.strategy_equity.index, r.strategy_equity, strategy_label, CATEGORICAL[0])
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
        strategy_label = _strategy_label(r)
        legend_items: list[tuple[str, str, str]] = [(strategy_label, CATEGORICAL[0], "line")]
        strategy_dd = r.strategy_equity / r.strategy_equity.cummax() - 1.0
        _add_line(fig, strategy_dd.index, strategy_dd, strategy_label, CATEGORICAL[0], width=1.5,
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
        headers = ["Statistic", _strategy_label(r), *(b.label for b in r.benchmarks)]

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
            height=34 + n_rows * 28 + TABLE_BOTTOM_PAD, font=dict(family=FONT_FAMILY),
        )
        return fig


def _add_line(fig: go.Figure, x, y, name: str, color: str, width: float = 2, dash: str | None = None,
              fill: str | None = None, fillcolor: str | None = None, value_format: str = ",.2f") -> None:
    # hoverinfo="none" suppresses Plotly's own popup but (per Plotly semantics,
    # unlike "skip") still fires plotly_hover with point data -- the press-and-hold
    # tooltip in _INTERACTION_SCRIPT reads that data to build one merged bubble.
    # `meta` smuggles the value's format spec through to that JS.
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name=name, line=dict(color=color, width=width, dash=dash),
        fill=fill, fillcolor=fillcolor,
        hoverinfo="none", meta=value_format,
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
        height=34 + len(rows) * 28 + TABLE_BOTTOM_PAD, font=dict(family=FONT_FAMILY),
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
    # legend box doesn't support. hovermode="x" keeps picking every trace at
    # the cursor's x into one event -- traces have hoverinfo="none" so Plotly
    # never draws its own box; _INTERACTION_SCRIPT reads that same event data
    # to show one merged tooltip bubble, only while the mouse is held down.
    # dragmode=False matters here even with fixedrange axes: Plotly still starts
    # its own box-zoom drag state on mousedown otherwise, which clears the active
    # hover (fires plotly_unhover) and would wipe our tooltip mid-press.
    base = dict(
        font=dict(family=FONT_FAMILY, size=13, color=INK_PRIMARY),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=SURFACE,
        margin=dict(l=56, r=24, t=8, b=36),
        height=408,  # +20% over the original 340px
        showlegend=False,
        hovermode="x",
        dragmode=False,
    )
    base.update(overrides)
    return base


def _style_axes(fig: go.Figure, x_fixedrange: bool = True, y_fixedrange: bool = True) -> None:
    # No native Plotly spikes here -- the crosshair is fully custom (see
    # _INTERACTION_SCRIPT) so it can stay live while the mouse button is held,
    # which Plotly's own hover/spike pipeline does not (it goes quiet during
    # a mousedown drag, discovered while building the press-and-hold tooltip).
    # x_fixedrange/y_fixedrange=False is only for the Price chart, which needs
    # real axis zoom/pan (see _price_figure) -- both stay fixed elsewhere.
    fig.update_xaxes(fixedrange=x_fixedrange, showgrid=False, linecolor=AXIS_LINE,
                      tickfont=dict(family=FONT_FAMILY, color=INK_MUTED, size=11))
    fig.update_yaxes(fixedrange=y_fixedrange, gridcolor=GRIDLINE, zerolinecolor=AXIS_LINE,
                      tickfont=dict(family=FONT_FAMILY, color=INK_MUTED, size=11),
                      title_font=dict(family=FONT_FAMILY, color=INK_SECONDARY, size=12))


def _strategy_label(r: BacktestResult) -> str:
    return f"{', '.join(r.symbols)}, '{r.strategy_name}' Strategy"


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
        return (
            f"{t.symbol} -- {t.entry_date:%b %d, %Y}<br>{t.entry_explanation}<br>"
            f"{t.shares:.2f} sh @ ${t.entry_price:.2f}"
        )

    def hover_exit(t: Trade) -> str:
        exit_date = f"{t.exit_date:%b %d, %Y}" if t.exit_date is not None else "(open)"
        return (
            f"{t.symbol} -- {exit_date}<br>{t.exit_explanation}<br>"
            f"{t.shares:.2f} sh @ ${t.exit_price:.2f}"
        )

    marker_line = dict(width=1, color=SURFACE)
    if buys:
        fig.add_trace(go.Scatter(
            x=[t.entry_date for t in buys],
            y=[reference_series.loc[t.entry_date] for t in buys],
            mode="markers", name="Buy",
            marker=dict(symbol="arrow-up", color=STATUS_GOOD, size=11, line=marker_line),
            hovertext=[hover_entry(t) for t in buys], hoverinfo="none",
        ))
        legend_items.append(("Buy", STATUS_GOOD, "arrow-up"))
    if signal_exits:
        fig.add_trace(go.Scatter(
            x=[t.exit_date for t in signal_exits],
            y=[reference_series.loc[t.exit_date] for t in signal_exits],
            mode="markers", name="Sell (signal)",
            marker=dict(symbol="arrow-down", color=STATUS_SERIOUS, size=11, line=marker_line),
            hovertext=[hover_exit(t) for t in signal_exits], hoverinfo="none",
        ))
        legend_items.append(("Sell (signal)", STATUS_SERIOUS, "arrow-down"))
    if stop_loss_exits:
        fig.add_trace(go.Scatter(
            x=[t.exit_date for t in stop_loss_exits],
            y=[reference_series.loc[t.exit_date] for t in stop_loss_exits],
            mode="markers", name="Sell (stop-loss)",
            marker=dict(symbol="x", color=STATUS_CRITICAL, size=9, line=marker_line),
            hovertext=[hover_exit(t) for t in stop_loss_exits], hoverinfo="none",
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
