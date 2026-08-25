from __future__ import annotations

import base64
import html
import math
import re
import webbrowser
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.offline as pyo
from plotly.subplots import make_subplots

from praxfolio.backtest import (
    AlwaysReentryPolicy,
    BacktestResult,
    Benchmark,
    ChandelierTrailingStop,
    GainCaptureTrailingStop,
    Metrics,
    MilestoneGainCaptureTrailingStop,
    PercentTrailingStop,
    ReentryPolicy,
    StopLossCooldownReentryPolicy,
    StopLossFreshConfirmationReentryPolicy,
    StopLossRecoveryReentryPolicy,
    Trade,
    TradeStatistics,
    TrailingStop,
    TrailingStopCooldownReentryPolicy,
    TrailingStopFreshConfirmationReentryPolicy,
    TrailingStopRecoveryReentryPolicy,
)
from praxfolio.models import SymbolInfo
from praxfolio.strategies import IndicatorThresholdStrategy, SMAThresholdStrategy, Strategy, TacticalAllocationStrategy

# Embedded (not linked) so the generated report stays a single self-contained
# file, same reasoning as inlining Plotly's own JS via pyo.get_plotlyjs().
_LOGO_DATA_URI = "data:image/png;base64," + base64.b64encode(
    (Path(__file__).parent / "assets" / "logo.png").read_bytes()
).decode("ascii")

# ---- Design tokens (dataviz skill reference palette + Apple system font stack) ----
FONT_FAMILY = "system-ui, -apple-system, 'Segoe UI', sans-serif"
SURFACE = "#ffffff"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e5e5e6"
AXIS_LINE = "#c7c7c9"
BORDER = "rgba(11,11,11,0.10)"
TABLE_OUTER_BORDER = "rgba(11,11,11,0.30)"
# Just an initial guess for the table figure's height, assuming uniform 28px
# rows -- _INTERACTION_SCRIPT's fitTableHeight() measures the real rendered
# content afterward and corrects for any row tall enough to have wrapped
# text, which this constant alone can't account for (see that function for
# why a fixed padding constant doesn't work: too little doesn't clear
# .table-wrap's 8px border-radius, too much leaves a visible gap on tables
# with little/no wrapping).
TABLE_BOTTOM_PAD = 14
CATEGORICAL = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
STATUS_GOOD = "#0ca30c"
STATUS_SERIOUS = "#ec835a"
STATUS_CRITICAL = "#d03b3b"
# Buy/sell trade-marker colors: deliberately a different AND brighter/more
# saturated green/red than STATUS_GOOD/STATUS_CRITICAL, since those are ALSO
# the increasing/decreasing candle colors shown on the very same chart in
# Candles view -- the more vivid, higher-saturation shades here keep the
# buy/sell arrows popping distinctly off the (more muted, natural-toned)
# candle bodies instead of blending in as "more of the same green/red".
BUY_COLOR = "#00c853"
SELL_COLOR = "#ff1744"


@dataclass(frozen=True)
class Theme:
    """Real, computable colors for the parts of a report Plotly itself draws
    (candles, lines, markers, table cells/borders, axes) -- Plotly bakes
    color VALUES into each figure's own JSON at generation time and renders
    via its own SVG pipeline, so it can't react to a CSS custom property the
    way the rest of the page's hand-written HTML/CSS can. EquityChart builds
    every figure once per theme (see to_html) so a runtime dark-mode toggle
    has real dark-styled data ready to swap in via Plotly.react, instead of
    only being able to re-theme the page chrome around the charts."""

    is_dark: bool
    page_bg: str
    surface: str
    header_bg: str
    shadow: str
    ink_primary: str
    ink_secondary: str
    ink_muted: str
    gridline: str
    axis_line: str
    border: str
    categorical: list[str]
    status_good: str
    status_serious: str
    status_critical: str
    buy_color: str
    sell_color: str


# The LIGHT theme mirrors the module-level constants above exactly (same
# names, same values) -- every existing --format-only-- hand-written HTML/CSS
# in this file keeps using those constants directly and is completely
# unaffected by dark mode's existence. Only the Plotly-figure-building
# functions take a Theme param at all.
LIGHT_THEME = Theme(
    is_dark=False,
    page_bg="#f6f6f7", surface=SURFACE, header_bg="#eeeeef",
    shadow="0 1px 3px rgba(11,11,11,0.06), 0 8px 24px rgba(11,11,11,0.04)",
    ink_primary=INK_PRIMARY, ink_secondary=INK_SECONDARY, ink_muted=INK_MUTED,
    gridline=GRIDLINE, axis_line=AXIS_LINE, border=BORDER,
    categorical=CATEGORICAL, status_good=STATUS_GOOD, status_serious=STATUS_SERIOUS,
    status_critical=STATUS_CRITICAL, buy_color=BUY_COLOR, sell_color=SELL_COLOR,
)
DARK_THEME = Theme(
    is_dark=True,
    page_bg="#121214",
    surface="#1c1d1f",
    header_bg="#26272b",
    shadow="0 1px 3px rgba(0,0,0,0.3), 0 8px 24px rgba(0,0,0,0.35)",
    ink_primary="#f2f1ee",
    ink_secondary="#b9b7b0",
    ink_muted="#87857d",
    gridline="#2c2d30",
    axis_line="#4a4b4e",
    border="rgba(255,255,255,0.12)",
    categorical=["#5b9bea", "#3ecf9a", "#f0b429", "#3ecf3e", "#8a7ae0", "#f16d6d", "#f5a0c0", "#f4936a"],
    status_good="#2fd12f",
    status_serious="#f2a181",
    status_critical="#e2585a",
    buy_color="#00e676",
    sell_color="#ff5252",
)


def _with_alpha(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    red, green, blue = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({red},{green},{blue},{alpha})"


def _theme_css_vars(theme: Theme) -> dict[str, str]:
    """Every CSS custom property the page's static (non-Plotly) HTML/CSS
    needs, derived from one Theme. Alpha washes are computed from the
    theme's OWN ink_primary/ink_muted/status colors, not hand-tuned per
    theme separately -- so a dark-tinted overlay-on-light-surface formula
    automatically becomes a light-tinted overlay-on-dark-surface one for
    whichever theme is passed in, with zero separate dark-specific tuning
    needed for any of these."""
    return {
        "page-bg": theme.page_bg,
        "surface": theme.surface,
        "header-bg": theme.header_bg,
        "shadow": theme.shadow,
        # Inverts the logo's dark ink to light in dark mode -- it's a raster
        # PNG, not colorable via any of the CSS custom properties above.
        "logo-filter": "invert(1)" if theme.is_dark else "none",
        "ink-primary": theme.ink_primary,
        "ink-secondary": theme.ink_secondary,
        "ink-muted": theme.ink_muted,
        "gridline": theme.gridline,
        "axis-line": theme.axis_line,
        # A small scale of ink-tinted overlay washes, reused across borders
        # AND backgrounds alike (a border and a background at the same
        # alpha are really the same "how much ink over the surface"
        # concept) -- named by strength, not by the one CSS property they
        # happened to be used for first.
        "wash-1": _with_alpha(theme.ink_primary, 0.04),
        "wash-2": _with_alpha(theme.ink_primary, 0.08),
        "wash-3": _with_alpha(theme.ink_primary, 0.10),
        "wash-4": _with_alpha(theme.ink_primary, 0.14),
        "wash-5": _with_alpha(theme.ink_primary, 0.18),
        "wash-6": _with_alpha(theme.ink_primary, 0.30),
        "wash-tiny": _with_alpha(theme.ink_primary, 0.035),
        "status-good": theme.status_good,
        "status-serious": theme.status_serious,
        "status-critical": theme.status_critical,
        "status-good-wash": _with_alpha(theme.status_good, 0.12),
        "status-serious-wash": _with_alpha(theme.status_serious, 0.12),
        "buy-color": theme.buy_color,
        "sell-color": theme.sell_color,
        "categorical-0": theme.categorical[0],
        "categorical-1": theme.categorical[1],
        "categorical-2": theme.categorical[2],
        "categorical-3": theme.categorical[3],
        "categorical-4": theme.categorical[4],
        "categorical-5": theme.categorical[5],
        "categorical-6": theme.categorical[6],
        "categorical-7": theme.categorical[7],
        # Tooltip background: "30% transparent" per an earlier request, i.e.
        # 70% opaque.
        "tooltip-bg": _with_alpha(theme.surface, 0.7),
        # Crosshair color at rest vs. while the mouse is held down.
        "spike-faint": _with_alpha(theme.ink_muted, 0.15),
        "spike-pressed": _with_alpha(theme.ink_muted, 0.7),
        # Press-and-hold-on-a-Milestone-marker overlay lines: a vertical guide
        # pinned to that milestone's exact bar (Milestone markers' own purple,
        # so it visually ties back to the "i" glyph) and a horizontal
        # "soft-red" line at that milestone's stop price (muted, not
        # fully-saturated, since it's a passive reference line, not an alert).
        "milestone-line-color": _with_alpha(theme.categorical[4], 0.55),
        "stop-line-color": _with_alpha(theme.status_critical, 0.55),
        # Same press-and-hold overlay, but for the entry (buy) price rather
        # than the stop -- a neutral ink color and a dotted (not dashed)
        # style specifically so it reads as a different KIND of reference
        # line at a glance, never mistaken for the stop line it sits
        # alongside.
        "entry-line-color": _with_alpha(theme.ink_secondary, 0.55),
        # Press-and-hold-on-a-Buy/Sell-marker trade connector (see
        # .qc-trade-link): the dotted diagonal joining that trade's entry
        # price to its exit price, tinted by which way the trade actually
        # went. Softened off the flat status colors the badges/tooltip use --
        # it's drawn ACROSS live chart content (candles, indicator lines),
        # not onto a label's own solid background.
        "trade-link-good": _with_alpha(theme.status_good, 0.8),
        "trade-link-bad": _with_alpha(theme.status_critical, 0.8),
    }


def _theme_css_block() -> str:
    """The full :root custom-property block, covering both themes. System
    preference (prefers-color-scheme) is the effective default whenever no
    explicit choice has been made yet; an explicit [data-theme] attribute
    (set by the settings toggle -- see _INTERACTION_SCRIPT) always wins over
    it, in either direction, which is why both the media query AND both
    [data-theme] rules redefine the exact same set of properties."""
    light_vars = _theme_css_vars(LIGHT_THEME)
    dark_vars = _theme_css_vars(DARK_THEME)

    def block(vars_: dict[str, str]) -> str:
        return "\n".join(f"      --{name}: {value};" for name, value in vars_.items())

    return (
        f"    :root {{\n{block(light_vars)}\n    }}\n"
        f"    @media (prefers-color-scheme: dark) {{\n"
        f"      :root {{\n{block(dark_vars)}\n      }}\n"
        f"    }}\n"
        f'    :root[data-theme="dark"] {{\n{block(dark_vars)}\n    }}\n'
        f'    :root[data-theme="light"] {{\n{block(light_vars)}\n    }}'
    )


_MARKER_GLYPHS = {"arrow-up": "▲", "arrow-down": "▼", "x": "✕", "diamond": "◆", "circle-open": "<b>i</b>"}

# No modebar / no drag-zoom / no scroll-zoom -- revisit later per request.
_CHART_CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "responsive": True}

# Zoom controls (Price and Equity charts -- see dragmode="pan" in
# _price_figure/_equity_figure and the zoomAction wiring in
# _INTERACTION_SCRIPT; Drawdown stays press-and-hold + fixed-range).
_ZOOM_CONTROLS_HTML = (
    '<div class="qc-zoom-controls">'
    '<span class="qc-zoom-btn" data-zoom-action="in" title="Zoom in">+</span>'
    '<span class="qc-zoom-btn" data-zoom-action="out" title="Zoom out">−</span>'
    '<span class="qc-zoom-btn" data-zoom-action="reset" title="Reset zoom">Reset</span>'
    "</div>"
)

# Jump-to-date control, on EVERY chart card (Price per symbol, Equity,
# Drawdown). The Year/Month/Day selects are left empty here and filled in at
# load time from the data's own bounds (see initDateJump in
# _INTERACTION_SCRIPT) -- the year list, and which months/days within an
# edge year actually exist, are properties of the loaded series, not of this
# static shell. Everything inside is class-addressed, never id-addressed: a
# multi-symbol Price section repeats this exact markup once per accordion
# item, so ids would collide.
#
# "All months"/"All days" are what make one picker cover a whole year, a
# whole month, or a single day without three separate controls -- the
# adaptive part. Presets sit below a divider since they bypass the selects
# entirely.
def _calendar_svg(size: int) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="5" width="18" height="16" rx="2.5"></rect>'
        '<path d="M3 10h18M8 3v4M16 3v4"></path>'
        "</svg>"
    )


# The picker's innards, shared verbatim by the per-chart control and the
# global one below -- same markup, same wiring, only the TARGET differs (see
# jumpTargetFor in _INTERACTION_SCRIPT): a header control moves its own chart,
# the global one moves every chart on the page.
_DATE_JUMP_POPOVER_HTML = (
    '<div class="qc-datejump-popover">'
    '<div class="qc-datejump-title">Jump to</div>'
    '<div class="qc-datejump-row"><label>Year</label><select class="qc-datejump-year"></select></div>'
    '<div class="qc-datejump-row"><label>Month</label><select class="qc-datejump-month"></select></div>'
    '<div class="qc-datejump-row"><label>Day</label><select class="qc-datejump-day"></select></div>'
    '<div class="qc-datejump-presets">'
    '<span class="qc-datejump-preset" data-preset="ytd">YTD</span>'
    '<span class="qc-datejump-preset" data-preset="1">1Y</span>'
    '<span class="qc-datejump-preset" data-preset="3">3Y</span>'
    '<span class="qc-datejump-preset" data-preset="5">5Y</span>'
    '<span class="qc-datejump-preset" data-preset="max">Max</span>'
    "</div>"
    '<span class="qc-datejump-go">Go</span>'
    "</div>"
)
_DATE_JUMP_HTML = (
    '<div class="qc-datejump">'
    f'<span class="qc-datejump-btn" title="Jump this chart to a date, month or year">{_calendar_svg(15)}</span>'
    f"{_DATE_JUMP_POPOVER_HTML}</div>"
)

# The page-level twin of the control above, docked bottom-left directly over
# the settings gear (a page-wide action belongs with the page's other
# page-wide control, not repeated in every card header). Its own Reset sits
# beside it and stays hidden until a global jump has actually been applied --
# see showGlobalReset; a per-chart jump or a plain zoom leaves it alone, since
# those already have their card's own Reset to undo them.
_GLOBAL_DATE_JUMP_HTML = (
    '<div class="qc-datejump qc-datejump--global" id="qc-global-datejump">'
    '<span class="qc-datejump-btn qc-global-btn" id="qc-global-datejump-btn" '
    f'title="Jump every chart to a date, month or year">{_calendar_svg(19)}</span>'
    f"{_DATE_JUMP_POPOVER_HTML}</div>"
    '<span class="qc-global-reset" id="qc-global-reset" '
    'title="Return every chart to its full range">Reset</span>'
)

# Reset-only variant of the controls above, for the Drawdown card: it never
# had zoom +/- (no drag-to-zoom there), but a jump -- global or its own
# header calendar -- can now move its x-range like any other chart, so it
# needs the same one-press way back to the full view. Shares .qc-zoom-btn's
# class (and therefore its existing click handler and its hide-when-collapsed
# rule) rather than repeating either.
_RESET_ONLY_HTML = (
    '<div class="qc-zoom-controls">'
    '<span class="qc-zoom-btn" data-zoom-action="reset" title="Reset zoom">Reset</span>'
    "</div>"
)

# Price-chart-only Line/Candles view toggle (see the price/candlestick trace
# pair in _price_figure and the viewToggle wiring in _INTERACTION_SCRIPT).
_VIEW_TOGGLE_HTML = (
    '<div class="qc-view-toggle">'
    '<span class="qc-view-btn qc-view-btn--active" data-view="line">Line</span>'
    '<span class="qc-view-btn" data-view="candles">Candles</span>'
    "</div>"
)

# Equity-chart-only Line/Candles toggle (see the strategy line + monthly
# candlestick trace pair in _equity_figure/_add_equity_candles and the
# equityViewToggle wiring in _INTERACTION_SCRIPT) -- same visibility-flip
# mechanism and pill-toggle look (and "Line"/"Candles" labels) as
# _VIEW_TOGGLE_HTML's own Price-chart switch, shares its "qc-view-toggle"
# wrapper class for that CSS -- including the collapsed-card hide rule --
# for free, but its own "qc-equity-view-btn" button class so its click
# handler's selector never also matches (and redundantly no-ops against) a
# Price chart's Line/Candles buttons.
_EQUITY_VIEW_TOGGLE_HTML = (
    '<div class="qc-view-toggle qc-equity-view-toggle">'
    '<span class="qc-equity-view-btn qc-equity-view-btn--active" data-view="line">Lines</span>'
    '<span class="qc-equity-view-btn" data-view="candles">Candles</span>'
    "</div>"
)

# Only shown once Candles is the active view (hidden via inline style,
# flipped by the Lines/Candles toggle's own click handler in
# _INTERACTION_SCRIPT) -- picks which of the four hidden candlestick
# traces _add_equity_candles built is the visible one. Month starts
# active, matching the period _add_equity_candles' first-visible default
# would otherwise leave ambiguous.
_EQUITY_PERIOD_TOGGLE_HTML = (
    '<div class="qc-view-toggle qc-equity-period-toggle" style="display:none;">'
    '<span class="qc-equity-period-btn" data-period="D">Day</span>'
    '<span class="qc-equity-period-btn" data-period="W">Week</span>'
    '<span class="qc-equity-period-btn qc-equity-period-btn--active" data-period="M">Month</span>'
    '<span class="qc-equity-period-btn" data-period="Y">Year</span>'
    "</div>"
)

# Orders-card-only "Reason" column toggle -- off by default (see .qc-orders-reason
# CSS and the checkbox wiring in _INTERACTION_SCRIPT), since the reason text can run
# long and most of the time the Type/Price/Quantity/Tag/P&L columns are all a glance
# at the blotter needs; opt in when you actually want to see WHY each fill happened.
_ORDERS_REASON_TOGGLE_HTML = (
    '<label class="qc-orders-reason-toggle">'
    '<input type="checkbox" class="qc-orders-reason-checkbox">'
    "<span>Show reason</span>"
    "</label>"
)

# Rotates 180deg when its ancestor .qc-section has .qc-section--collapsed
# (see that CSS rule) -- an SVG path rather than a Unicode chevron glyph so
# the rotation stays visually crisp regardless of whatever font the report
# happens to render with.
_CHEVRON_SVG = (
    '<svg class="qc-chevron" viewBox="0 0 12 8" width="12" height="8" aria-hidden="true">'
    '<path d="M1 1.5L6 6.5L11 1.5" fill="none" stroke="currentColor" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round" /></svg>'
)


def _section_header_html(title_html: str, controls_html: str = "") -> str:
    # Shared by every top-level card (Price/Equity/Drawdown/Configuration/
    # Statistics) AND each per-symbol accordion item nested inside a
    # multi-symbol Price section -- one collapse mechanism at both nesting
    # levels (see .qc-section/-toggle/-body CSS and the delegated click
    # handler in _INTERACTION_SCRIPT) instead of a separate implementation
    # for the "outer card" vs. "accordion item" case. `title_html` is
    # trusted, pre-built markup (callers escape their own plain text via
    # html.escape, or build richer markup like _symbol_title_html) -- not
    # escaped again here, so a per-symbol title's styled spans render
    # instead of showing up as literal tag text.
    return (
        '<div class="qc-card-header">'
        '<div class="qc-section-toggle">'
        f"{_CHEVRON_SVG}"
        f'<div class="card-title">{title_html}</div>'
        "</div>"
        f'<div class="qc-card-header-controls">{controls_html}</div>'
        "</div>"
    )

_METRICS_ROWS = [
    ("Total Contributed", "total_contributed", lambda v: f"${v:,.2f}"),
    ("Total Return", "total_return", lambda v: f"{v:+.2%}"),
    ("CAGR", "cagr", lambda v: f"{v:+.2%}"),
    ("Sharpe Ratio", "sharpe", lambda v: f"{v:.2f}"),
    ("Volatility (Annualized)", "volatility", lambda v: f"{v:.2%}"),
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
    ("Avg Trade Volatility", "average_trade_volatility_percent", lambda v: f"{v:.2f}%"),
    ("Best Trade", "best_trade", lambda v: _trade_summary(v)),
    ("Worst Trade", "worst_trade", lambda v: _trade_summary(v)),
]

_PAGE_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<!-- Without this, mobile Safari assumes the ~980px desktop viewport this
     page was designed against and scales the whole rendered result down to
     fit the physical screen (~390pt on a phone), shrinking every axis label
     and table cell to roughly 40% size rather than reflowing anything. The
     @media block at the end of <style> is what actually spends the real
     pixels this unlocks. -->
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>{title}</title>
<style>
{theme_css}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    /* Top padding is bigger than the other three sides on purpose -- it
       reserves a guaranteed gutter for the header logo, which sits OUTSIDE
       every card via .header-logo's negative (bottom:100%) position, as a
       masthead above the card rather than a mark beside it (the logo is a
       wide wordmark, not a compact square mark, so it reads better as a
       banner than squeezed into a narrow side gutter). */
    padding: 88px 16px 64px 16px;
    background: var(--page-bg);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    color: var(--ink-primary);
    display: flex;
    flex-direction: column;
    align-items: center;
    /* Hidden until _INTERACTION_SCRIPT's first applyAppearance() call adds
       qc-ready (see below) -- every chart above this point in the page has
       already drawn once in Plotly's baked-in LIGHT colors by the time that
       script runs (it sits after every chart's own embedded <script>), so
       without this, a dark-mode load flashes visibly light before the
       correction lands. visibility (not display) so Plotly still measures
       real layout while hidden, instead of sizing against a collapsed box. */
    visibility: hidden;
  }}
  html.qc-ready body {{ visibility: visible; }}
  .card {{
    width: 100%;
    max-width: 1188px;
    background: var(--surface);
    border-radius: 20px;
    border: 1px solid var(--wash-2);
    box-shadow: var(--shadow);
    padding: 24px 28px;
    margin-bottom: 20px;
    transition: padding 0.15s ease;
  }}
  /* Collapsed cards hug just the header row -- the full 24px top+bottom
     padding is sized for a card that also has chart/table content below
     the header; with that content display:none'd, the bottom half of that
     padding was just dead space under the title. */
  .card.qc-section--collapsed {{
    padding-top: 14px;
    padding-bottom: 14px;
  }}
  .qc-chart-card {{
    /* Safari can otherwise start a native text/element-selection drag on
       press-and-move over the chart's SVG content, which swallows the press
       before our own pointerdown handler's state ever gets a chance to show. */
    user-select: none;
    -webkit-user-select: none;
  }}
  /* Plotly picks this rect's cursor class (cursor-ew-resize here) from the
     x/y axis fixedrange settings alone, regardless of dragmode -- so it
     shows the same "<->" resize cursor whether or not panning is actually
     active. Overridden here with higher selector specificity than Plotly's
     own single-class rule so it doesn't fight our own axis-drag-zoom cursor
     logic (that's set directly on the graph div, outside this rect, over
     the axis-label margins only). */
  .qc-chart-card[data-qc-mode="hover"] .nsewdrag.drag {{
    cursor: pointer !important;
  }}
  .card-title {{
    font-size: 18px;
    font-weight: 700;
    color: var(--ink-secondary);
    letter-spacing: 0.01em;
    line-height: 1;
  }}
  /* Per-symbol identity (see _symbol_title_html): ticker, company/fund
     name, and exchange step down in emphasis left to right -- bold+
     darkest for the ticker itself, lighter weight and smaller for the
     name, lighter/smaller still for the exchange. Self-sufficient font
     sizing/weight (not inherited from a .card-title parent) since this
     renders both inside a multi-symbol accordion item's own .card-title
     AND inside the single-symbol Price card's standalone .qc-price-identity
     line below its "Price" header. */
  .card-title-symbol {{ font-weight: 700; font-size: 18px; color: var(--ink-primary); }}
  .card-title-name {{ font-weight: 500; font-size: 15px; color: var(--ink-secondary); margin-left: 8px; }}
  .card-title-exchange {{ font-weight: 500; font-size: 13px; color: var(--ink-muted); margin-left: 8px; }}
  .qc-price-identity {{ margin-bottom: 10px; }}
  .qc-description-text {{
    margin: 0;
    font-size: 14px;
    line-height: 1.6;
    color: var(--ink-secondary);
  }}
  .qc-allocation-pipeline {{
    margin-bottom: 4px;
  }}
  .qc-allocation-caption {{
    font-size: 12px;
    font-style: italic;
    color: var(--ink-muted);
    margin-top: 12px;
    line-height: 1.5;
  }}
  .qc-allocation-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }}
  .qc-allocation-table th {{
    text-align: left;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--ink-muted);
    padding: 0 10px 8px 0;
    border-bottom: 1px solid var(--wash-4);
  }}
  .qc-allocation-table td {{
    padding: 9px 10px 9px 0;
    border-bottom: 1px solid var(--wash-1);
    color: var(--ink-secondary);
    vertical-align: top;
    line-height: 1.5;
  }}
  .qc-allocation-table tr:last-child td {{
    border-bottom: none;
  }}
  .qc-allocation-num {{
    color: var(--ink-muted);
    font-variant-numeric: tabular-nums;
    width: 18px;
  }}
  .qc-allocation-name {{
    color: var(--ink-primary);
    font-weight: 600;
    white-space: nowrap;
    text-transform: capitalize;
  }}
  .qc-allocation-pick {{
    color: var(--ink-primary);
  }}
  .qc-allocation-arrow {{
    color: var(--ink-muted);
    margin-right: 4px;
  }}
  .qc-allocation-symbol {{
    font-weight: 600;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
  }}
  .qc-allocation-indicator {{
    color: var(--categorical-0);
    font-weight: 600;
  }}
  .qc-allocation-default-badge {{
    color: var(--status-good);
    font-weight: 700;
    font-size: 10.5px;
    letter-spacing: 0.03em;
    text-transform: uppercase;
  }}
  .qc-card-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    /* Lives here (not on .card-title itself) so it's a normal block margin
       pushing .qc-section-body down, rather than a flex-item margin inside
       this same row -- a margin on just one flex item (the title) also
       grows that item's OWN cross-axis box, which then throws off
       align-items:center's vertical centering of the chevron beside it. */
    margin-bottom: 10px;
  }}
  .qc-section--collapsed > .qc-card-header {{ margin-bottom: 0; }}
  .qc-card-header-controls {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .qc-section-toggle {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    user-select: none;
    min-width: 0;
  }}
  .qc-chevron {{
    flex: none;
    color: var(--ink-muted);
    transition: transform 0.15s ease, color 0.15s ease;
  }}
  .qc-section-toggle:hover .qc-chevron {{ color: var(--ink-secondary); }}
  .qc-section-toggle:hover .card-title {{ color: var(--ink-primary); }}
  .qc-section--collapsed > .qc-card-header .qc-chevron {{ transform: rotate(180deg); }}
  .qc-section--collapsed > .qc-section-body {{ display: none; }}
  .qc-accordion {{ display: flex; flex-direction: column; gap: 12px; }}
  .qc-accordion-item {{
    border: 1px solid var(--wash-3);
    border-radius: 14px;
    padding: 14px 16px 16px;
    transition: padding 0.15s ease;
  }}
  .qc-accordion-item.qc-section--collapsed {{
    padding-top: 8px;
    padding-bottom: 8px;
  }}
  /* One bordered, rounded pill around the whole group (same treatment as
     .qc-view-toggle right next to it), not three separately-bordered
     buttons floating with a gap between them. */
  .qc-zoom-controls {{
    display: flex;
    gap: 2px;
    background: var(--wash-1);
    border: 1px solid var(--wash-2);
    border-radius: 999px;
    padding: 2px;
  }}
  .qc-zoom-btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 28px;
    height: 28px;
    padding: 0 10px;
    border-radius: 999px;
    font-size: 13px;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    color: var(--ink-secondary);
    cursor: pointer;
    user-select: none;
    transition: height 0.15s ease, font-size 0.15s ease, min-width 0.15s ease;
  }}
  .qc-zoom-btn:hover {{ background: var(--wash-2); }}
  .qc-zoom-btn:active {{ background: var(--wash-4); }}
  .qc-view-toggle {{
    display: flex;
    background: var(--wash-1);
    border: 1px solid var(--wash-2);
    border-radius: 999px;
    padding: 2px;
  }}
  .qc-view-btn, .qc-equity-view-btn, .qc-equity-period-btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    height: 24px;
    padding: 0 12px;
    border-radius: 999px;
    font-size: 13px;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    color: var(--ink-muted);
    cursor: pointer;
    user-select: none;
    transition: height 0.15s ease, font-size 0.15s ease;
  }}
  /* Collapsed price cards/accordion items hide the Line/Candles + zoom
     controls entirely -- there's no chart visible to act on, so the
     buttons are dead weight that only made the collapsed header row
     taller than the plain title text needed. The underlying Line/Candles
     and zoom state is untouched by this (still applies once re-expanded),
     only their visibility changes. */
  .qc-section--collapsed .qc-zoom-controls,
  .qc-section--collapsed .qc-datejump,
  .qc-section--collapsed .qc-view-toggle,
  .qc-section--collapsed .qc-orders-reason-toggle {{
    display: none;
  }}
  .qc-view-btn:hover, .qc-equity-view-btn:hover, .qc-equity-period-btn:hover {{ color: var(--ink-secondary); }}
  .qc-view-btn--active, .qc-equity-view-btn--active, .qc-equity-period-btn--active {{
    background: var(--surface);
    color: var(--ink-primary);
    box-shadow: 0 1px 2px var(--wash-4);
  }}
  .header-card {{
    padding: 26px 30px 34px;
    position: relative;
    background: var(--header-bg);
    border: 1px solid var(--wash-4);
  }}
  .header-wrap {{ position: relative; width: 100%; max-width: 1188px; }}
  .header-logo {{
    position: absolute;
    left: 0;
    bottom: 100%;
    margin-bottom: 18px;
    height: 36px;
    width: auto;
    /* The logo is a raster PNG (dark ink baked into the pixels), not
       CSS-colorable the way hand-written HTML/SVG here is -- inverting it
       in dark mode is the one CSS-only way to keep it visible against a
       dark surface without needing a second logo asset. */
    filter: var(--logo-filter, none);
  }}
  .header-row {{ display: flex; align-items: center; gap: 28px; }}
  .header-identity {{ flex: 1 1 auto; min-width: 0; }}
  .header-kicker {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 6px;
  }}
  .header-headline-line {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .header-headline {{ font-size: 28px; font-weight: 700; letter-spacing: -0.01em; color: var(--ink-primary); }}
  .header-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: var(--wash-2);
    border-radius: 999px;
    padding: 4px 12px 4px 4px;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink-secondary);
  }}
  .header-pill-icon {{
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: var(--ink-primary);
    color: var(--surface);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 10.5px;
    font-weight: 800;
    flex: none;
    letter-spacing: -0.02em;
  }}
  .header-meta {{ font-size: 13px; color: var(--ink-muted); margin-top: 9px; }}
  .header-config-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }}
  .header-config-pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    border: 1px solid var(--wash-5);
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--ink-secondary);
  }}
  .header-config-pill-key {{ font-weight: 500; opacity: 0.7; }}
  .header-config-pill--has-info {{ cursor: help; }}
  /* Groups Entry Stop-Loss / Trailing / Re-entry into one soft-bordered
     cluster -- they only mean anything in relation to each other, unlike a
     plain strategy parameter pill (e.g. SMA) sitting outside this group.
     Individual pills lose their own border and pick up the surface color
     instead (see the override just below), so they read as chips resting
     inside the group's own soft border rather than a border-within-a-border. */
  .header-stop-group {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    border: 1px solid var(--wash-4);
    border-radius: 999px;
    padding: 3px;
    background: var(--wash-1);
  }}
  .header-stop-group .header-config-pill {{
    border: none;
    background: var(--surface);
  }}
  .header-divider {{ width: 1px; align-self: stretch; background: var(--wash-4); flex: none; }}
  .header-performance {{
    flex: none;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 4px;
    min-width: 220px;
  }}
  .header-perf-label {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-muted);
  }}
  .header-perf-main {{ display: flex; align-items: center; gap: 10px; }}
  .header-sparkline {{ flex: none; display: block; }}
  .header-perf-value {{
    font-size: 32px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1;
  }}
  .header-perf-no-contrib {{ font-size: 12px; color: var(--ink-muted); font-variant-numeric: tabular-nums; }}
  .header-perf-secondary {{ font-size: 13px; color: var(--ink-secondary); font-variant-numeric: tabular-nums; }}
  .header-perf-secondary b {{ color: var(--ink-primary); font-weight: 600; }}
  .header-vs-chip {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    font-weight: 600;
    border-radius: 999px;
    padding: 4px 10px;
    font-variant-numeric: tabular-nums;
  }}
  .header-generated-tag {{
    position: absolute;
    right: 30px;
    bottom: 10px;
    font-size: 10.5px;
    color: var(--ink-muted);
    opacity: 0.75;
  }}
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
    background: var(--wash-1);
    border: 1px solid var(--wash-2);
    border-radius: 999px;
    padding: 5px 12px 5px 8px;
    font-size: 12px;
    color: var(--ink-secondary);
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
    border-radius: 8px;
    overflow: hidden;
    border: 1.5px solid var(--wash-6);
  }}
  .qc-orders-wrap {{
    border-radius: 8px;
    overflow: hidden;
    border: 1.5px solid var(--wash-6);
  }}
  .qc-orders-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
  }}
  .qc-orders-table th, .qc-orders-table td {{
    padding: 7px 12px;
    text-align: right;
    border-bottom: 1px solid var(--wash-2);
    white-space: nowrap;
  }}
  .qc-orders-table th {{
    background: var(--wash-1);
    color: var(--ink-muted);
    font-weight: 600;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.02em;
  }}
  .qc-orders-table th:first-child, .qc-orders-table td:first-child,
  .qc-orders-table th:nth-child(2), .qc-orders-table td:nth-child(2) {{
    text-align: left;
  }}
  .qc-orders-table td.qc-orders-symbol {{ font-weight: 600; }}
  /* Hidden by default (see _ORDERS_REASON_TOGGLE_HTML's own comment) --
     .qc-orders-wrap--show-reason is added by the checkbox's change handler
     in _INTERACTION_SCRIPT, not present at initial render. */
  .qc-orders-table .qc-orders-reason {{ display: none; white-space: normal; text-align: left; }}
  .qc-orders-wrap--show-reason .qc-orders-reason {{ display: table-cell; }}
  .qc-orders-reason-toggle {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink-secondary);
    cursor: pointer;
    user-select: none;
  }}
  .qc-orders-table tr.qc-orders-buy td.qc-orders-type {{ color: var(--status-good); }}
  .qc-orders-table tr.qc-orders-sell td.qc-orders-type {{ color: var(--status-critical); }}
  .qc-orders-table tbody tr:hover {{ background: var(--wash-1); }}
  .qc-orders-table th.qc-orders-sortable {{ cursor: pointer; user-select: none; }}
  .qc-orders-table th.qc-orders-sortable:hover {{ color: var(--ink-primary); }}
  .qc-orders-sort-arrow {{ margin-left: 4px; display: inline-block; }}
  .qc-pager {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 14px;
    padding: 12px 0 4px;
  }}
  .qc-pager-btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 26px;
    height: 26px;
    border-radius: 6px;
    color: var(--ink-secondary);
    cursor: pointer;
    user-select: none;
    font-size: 12px;
  }}
  .qc-pager-btn:hover {{ background: var(--wash-1); color: var(--ink-primary); }}
  .qc-pager-label {{ font-size: 13px; color: var(--ink-secondary); }}
  .qc-pager-input {{
    width: 48px;
    height: 26px;
    border-radius: 6px;
    border: 1px solid var(--wash-5);
    background: var(--surface);
    color: var(--ink-primary);
    text-align: center;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
  }}
  .qc-pager-input::-webkit-outer-spin-button, .qc-pager-input::-webkit-inner-spin-button {{
    -webkit-appearance: none;
    margin: 0;
  }}
  .qc-tooltip {{
    position: fixed;
    z-index: 9999;
    pointer-events: none;
    display: none;
    background: var(--tooltip-bg);
    border: 1px solid var(--wash-3);
    border-radius: 10px;
    padding: 8px 12px;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 12.5px;
    color: var(--ink-primary);
    box-shadow: 0 4px 16px var(--wash-4);
    line-height: 1.6;
    white-space: nowrap;
  }}
  .qc-tooltip-date {{
    font-weight: 700;
    font-size: 12px;
    color: var(--ink-secondary);
    margin-bottom: 5px;
    padding-bottom: 5px;
    border-bottom: 1px solid var(--wash-3);
  }}
  .qc-tooltip-row {{
    display: flex;
    gap: 7px;
    align-items: flex-start;
  }}
  .qc-tooltip-row + .qc-tooltip-row {{ margin-top: 3px; }}
  .qc-tooltip-trade-header {{
    font-weight: 600;
    color: var(--ink-secondary);
    margin-bottom: 3px;
    padding-bottom: 3px;
    border-bottom: 1px solid var(--wash-2);
  }}
  .qc-tooltip-wrap {{
    display: inline-block;
    white-space: normal;
    max-width: 260px;
  }}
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
  /* Fixed-size readout, always visible above the plot -- unlike .qc-tooltip
     (which floats at the cursor and can sit over the very bars it's
     describing), this never moves and never changes height: hovering a
     quiet bar vs. a stop-loss exit with a long explanation looks different
     in content only, never in footprint. "price" kind (OHLC/RSI/SMA/trade
     events, one per symbol) and "lines" kind (Equity/Drawdown's plain
     multi-series list) get their own fixed heights since their content
     shapes genuinely differ -- each is still internally fixed. */
  .qc-readout {{
    border: 1px solid var(--wash-3);
    border-radius: 10px;
    padding: 6px 14px;
    margin-bottom: 12px;
    font-size: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 3px;
  }}
  .qc-readout[data-qc-readout-kind="price"] {{ height: 62px; }}
  .qc-readout[data-qc-readout-kind="lines"] {{ height: 34px; }}
  /* Equity only (see readout_kind in to_html()) -- one line for a Sold leg
     and a second for a Bought leg (see renderLinesReadout), each carrying
     its own reason text (Trade.entry_explanation/exit_explanation) inline --
     same fixed 3-line height as "candles-summary" below, so switching
     between a same-day rotation and a quiet holding bar never jitters the
     box. */
  .qc-readout[data-qc-readout-kind="lines-event"] {{ height: 90px; }}
  /* Equity's Candles view (see the equityViewToggle click handler in
     _INTERACTION_SCRIPT, which swaps this attribute at toggle time, not
     build time) -- 3 lines (equity total + return, vs-benchmark + trade
     count, best/worst trade), taller than "lines-event"'s 2. Switching
     Lines/Candles is a deliberate view change, not something that happens
     mid-hover, so this height difference is never something the reader
     sees jump while just moving the mouse across one view. */
  .qc-readout[data-qc-readout-kind="candles-summary"] {{ height: 90px; }}
  .qc-ro-line {{
    display: flex;
    align-items: baseline;
    gap: 8px;
    white-space: nowrap;
    overflow: hidden;
    min-width: 0;
  }}
  /* Only the date and the O/H/L/C (+ indicator) VALUES get a fixed slot --
     those are the numbers actually being tracked bar to bar, and a 1-digit
     vs. 2-digit day or a 2 vs. 4-figure price visibly shifting everything
     after it is what "moving so much" meant. The event label (Buy/Sell/
     Holding) does NOT get one -- that reads as gappy for short labels like
     "Holding", and dense/close beats aligned there; the reason right after
     it just follows immediately with one normal word-space. --qc-num-w is
     computed once per chart in attach() (see sizeReadoutNumWidths), sized
     to THIS symbol's own actual price range, not a generic worst case --
     denser for a $5 ETF than a $700 one. */
  .qc-ro-date {{ font-weight: 700; color: var(--ink-primary); flex: none; display: inline-block; width: 92px; font-variant-numeric: tabular-nums; }}
  .qc-ro-ohlc {{ color: var(--ink-secondary); flex: none; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .qc-ro-ohlc b {{ color: var(--ink-primary); font-weight: 700; }}
  .qc-ro-num {{ display: inline-block; width: var(--qc-num-w, 5ch); text-align: left; margin-right: 7px; }}
  .qc-ro-daydot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-left: 2px; flex: none; }}
  .qc-ro-ind {{ color: var(--ink-muted); flex: none; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .qc-ro-ind b {{ color: var(--ink-secondary); font-weight: 700; }}
  .qc-ro-ind .qc-ro-num {{ width: var(--qc-ind-num-w, 4ch); }}
  .qc-ro-ev {{ font-weight: 700; flex: none; white-space: nowrap; }}
  .qc-ro-reason {{ flex: 1 1 auto; min-width: 0; color: var(--ink-secondary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .qc-ro-reason em {{ color: var(--ink-primary); font-style: normal; font-weight: 600; }}
  .qc-ro-shares {{ flex: none; color: var(--ink-muted); font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .qc-ro-result {{ flex: none; font-weight: 700; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .qc-ro-empty {{ color: var(--ink-muted); font-style: italic; }}
  /* Equity/Drawdown's own single-line readout -- just the strategy's own
     line (color dot + name + current value), not every benchmark too (that
     read as too long/busy in practice). */
  .qc-ro-lines {{ display: flex; align-items: baseline; gap: 10px; overflow: hidden; white-space: nowrap; min-width: 0; font-variant-numeric: tabular-nums; }}
  .qc-ro-sym {{ display: inline-flex; align-items: baseline; gap: 5px; flex: none; }}
  .qc-ro-sym-dot {{ width: 7px; height: 7px; border-radius: 2px; flex: none; }}
  .qc-crosshair {{
    position: fixed;
    z-index: 9998;
    pointer-events: none;
    display: none;
    width: 0;
    border-left-width: 1.5px;
    border-left-style: dashed;
  }}
  .qc-crosshair-h {{
    position: fixed;
    z-index: 9998;
    pointer-events: none;
    display: none;
    height: 0;
    border-top-width: 1.5px;
    border-top-style: dashed;
  }}
  .qc-axis-badge {{
    position: fixed;
    z-index: 9999;
    pointer-events: none;
    display: none;
    background: var(--ink-primary);
    color: var(--surface);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 7px;
    border-radius: 4px;
    white-space: nowrap;
  }}
  .qc-milestone-vline {{
    position: fixed;
    z-index: 9998;
    pointer-events: none;
    display: none;
    width: 0;
    border-left-width: 1.5px;
    border-left-style: dashed;
    border-left-color: var(--milestone-line-color);
  }}
  .qc-stopline {{
    position: fixed;
    z-index: 9998;
    pointer-events: none;
    display: none;
    height: 0;
    border-top-width: 1.5px;
    border-top-style: dashed;
    border-top-color: var(--stop-line-color);
  }}
  .qc-axis-badge-stop {{
    position: fixed;
    z-index: 9999;
    pointer-events: none;
    display: none;
    background: var(--status-critical);
    color: var(--surface);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 7px;
    border-radius: 4px;
    white-space: nowrap;
  }}
  .qc-entryline {{
    position: fixed;
    z-index: 9998;
    pointer-events: none;
    display: none;
    height: 0;
    border-top-width: 1.5px;
    border-top-style: dotted;
    border-top-color: var(--entry-line-color);
  }}
  .qc-axis-badge-entry {{
    position: fixed;
    z-index: 9999;
    pointer-events: none;
    display: none;
    background: var(--ink-secondary);
    color: var(--surface);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 7px;
    border-radius: 4px;
    white-space: nowrap;
  }}
  .qc-settings-gear {{
    position: fixed;
    left: 24px;
    bottom: 24px;
    z-index: 10000;
    width: 44px;
    height: 44px;
    border-radius: 50%;
    background: var(--surface);
    border: 1px solid var(--wash-3);
    box-shadow: var(--shadow);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    cursor: pointer;
    user-select: none;
    color: var(--ink-secondary);
  }}
  .qc-settings-gear:hover {{ color: var(--ink-primary); }}
  .qc-settings-popover {{
    position: fixed;
    left: 24px;
    /* Clears BOTH bottom-left buttons (the gear at 24 and the global jump
       button stacked above it at 76), not just the gear it belongs to. */
    bottom: 130px;
    z-index: 10000;
    display: none;
    background: var(--surface);
    border: 1px solid var(--wash-3);
    border-radius: 14px;
    box-shadow: var(--shadow);
    padding: 16px;
    width: 240px;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  }}
  .qc-settings-popover--open {{ display: block; }}
  .qc-settings-title {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 10px;
  }}
  .qc-appearance-toggle {{
    display: flex;
    background: var(--wash-1);
    border: 1px solid var(--wash-2);
    border-radius: 999px;
    padding: 3px;
    gap: 2px;
  }}
  .qc-appearance-btn {{
    flex: 1 1 0;
    display: flex;
    align-items: center;
    justify-content: center;
    height: 30px;
    border-radius: 999px;
    font-size: 14px;
    color: var(--ink-muted);
    cursor: pointer;
    user-select: none;
  }}
  .qc-appearance-btn:hover {{ color: var(--ink-secondary); }}
  .qc-appearance-btn--text {{ font-size: 11.5px; font-weight: 600; }}
  .qc-appearance-btn--active {{
    background: var(--surface);
    color: var(--ink-primary);
    box-shadow: 0 1px 2px var(--wash-4);
  }}
  .qc-settings-check {{
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 12.5px;
    color: var(--ink-secondary);
    cursor: pointer;
    user-select: none;
    padding: 7px 2px;
  }}
  .qc-settings-check input {{ cursor: pointer; }}
  /* The readout box defaults ON, the floating tooltip OFF (see
     applyHoverInfoSettings in _INTERACTION_SCRIPT) -- this class is only
     ever added to hide the readout when the user explicitly turns it back
     off; the bubble's own on/off instead gates its JS at render() time,
     since its visibility was already fully JS-driven (never just CSS)
     before this setting existed. */
  /* Press-and-hold-on-a-trade-marker connector. ONE viewport-sized fixed SVG
     for the whole page, not one per chart -- same "single shared overlay
     element, moved onto whichever chart currently owns the cursor" pattern
     every other overlay here already uses (.qc-crosshair, .qc-stopline, ...).
     Both this and the percentage pill fade rather than snap: they appear
     mid-gesture over content the reader is already looking at, where an
     instant hard-edged appearance reads as a flicker. They're also never
     display:none'd -- staying in the layout at opacity 0 is what lets the
     fade run in BOTH directions (pointer-events:none keeps them inert). */
  .qc-trade-overlay {{
    position: fixed;
    left: 0;
    top: 0;
    width: 100%;
    height: 100%;
    z-index: 9997;
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.14s ease-out;
  }}
  .qc-trade-link {{
    fill: none;
    stroke-width: 1.6px;
    stroke-linecap: round;
    /* Cut dots, not a solid rule -- a continuous line reads as one more
       indicator plotted on the chart, rather than a transient measurement
       between two events. */
    stroke-dasharray: 2 6;
  }}
  .qc-trade-guide {{
    fill: none;
    stroke: var(--entry-line-color);
    stroke-width: 1px;
    stroke-linecap: round;
    stroke-dasharray: 1 5;
  }}
  .qc-trade-dot {{ stroke: var(--surface); stroke-width: 1.5px; }}
  .qc-trade-pill {{
    position: fixed;
    z-index: 9999;
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.14s ease-out;
    color: var(--surface);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 12.5px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    white-space: nowrap;
    box-shadow: var(--shadow);
  }}
  /* Jump-to-date control (see _DATE_JUMP_HTML): a calendar button in the card
     header opening a popover of Year/Month/Day selects. position:absolute
     against its own wrapper rather than fixed like the page-level settings
     popover -- there's one of these per chart card, and each has to stay
     glued to the button that opened it. .card sets no overflow, so hanging
     below the header row is fine. */
  .qc-datejump {{ position: relative; display: inline-flex; }}
  .qc-datejump-btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 999px;
    background: var(--wash-1);
    border: 1px solid var(--wash-2);
    color: var(--ink-secondary);
    cursor: pointer;
    user-select: none;
  }}
  .qc-datejump-btn:hover {{ background: var(--wash-2); color: var(--ink-primary); }}
  .qc-datejump--open .qc-datejump-btn {{ background: var(--wash-4); color: var(--ink-primary); }}
  /* Deliberately plain: opaque fill, one flat border, small square corners,
     no drop shadow and no translucent wash fills anywhere inside. It's a
     small form, and a form reads better as a plain panel than as a floating
     translucent card. The border is a step stronger than the surrounding
     chrome uses (wash-4, not wash-3) because it is now the ONLY thing
     separating the panel from the chart underneath it. */
  .qc-datejump-popover {{
    position: absolute;
    right: 0;
    top: 38px;
    z-index: 10000;
    display: none;
    /* Sized so all five preset buttons fit on ONE row -- at a narrower width
       "Max" wrapped alone onto a second line, which read like a separate
       control rather than the last of a set. */
    width: 232px;
    background: var(--surface);
    border: 1px solid var(--wash-4);
    border-radius: 6px;
    padding: 12px;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    cursor: default;
  }}
  .qc-datejump--open .qc-datejump-popover {{ display: block; }}
  .qc-datejump-title {{
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-secondary);
    margin-bottom: 10px;
  }}
  .qc-datejump-row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .qc-datejump-row label {{ flex: none; width: 42px; font-size: 12px; color: var(--ink-secondary); }}
  .qc-datejump-row select {{
    flex: 1 1 auto;
    min-width: 0;
    height: 28px;
    padding: 0 6px;
    border-radius: 4px;
    border: 1px solid var(--wash-4);
    background: var(--surface);
    color: var(--ink-primary);
    font-family: inherit;
    font-size: 12.5px;
    cursor: pointer;
  }}
  .qc-datejump-row select:disabled {{ color: var(--ink-muted); cursor: default; }}
  .qc-datejump-presets {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin: 12px 0 10px;
    padding-top: 10px;
    border-top: 1px solid var(--wash-2);
  }}
  .qc-datejump-preset {{
    padding: 3px 8px;
    border-radius: 4px;
    background: var(--surface);
    border: 1px solid var(--wash-4);
    font-size: 11.5px;
    color: var(--ink-secondary);
    cursor: pointer;
    user-select: none;
  }}
  .qc-datejump-preset:hover {{ background: var(--wash-2); color: var(--ink-primary); }}
  .qc-datejump-go {{
    display: block;
    text-align: center;
    height: 28px;
    line-height: 28px;
    border-radius: 4px;
    background: var(--ink-primary);
    color: var(--surface);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    user-select: none;
  }}
  .qc-datejump-go:hover {{ opacity: 0.88; }}
  /* Page-level jump control, stacked directly above the settings gear and
     sized/styled to match it exactly -- the two are the page's only two
     always-on-screen controls, so they read as one pair rather than as two
     unrelated floating buttons. Its popover opens UPWARD (bottom, not top)
     since there is no room below it. */
  .qc-datejump--global {{
    position: fixed;
    left: 24px;
    bottom: 76px;
    z-index: 10000;
  }}
  .qc-global-btn {{
    width: 44px;
    height: 44px;
    border-radius: 50%;
    background: var(--surface);
    border: 1px solid var(--wash-3);
    box-shadow: var(--shadow);
  }}
  .qc-global-btn:hover {{ background: var(--surface); color: var(--ink-primary); }}
  .qc-datejump--global.qc-datejump--open .qc-global-btn {{
    background: var(--wash-2);
    color: var(--ink-primary);
  }}
  .qc-datejump--global .qc-datejump-popover {{
    right: auto;
    left: 0;
    top: auto;
    bottom: 52px;
  }}
  /* Hidden until a GLOBAL jump has been applied (see showGlobalReset) -- a
     per-chart jump or a plain zoom is undone by that card's own Reset, so
     summoning a page-level one for those would be offering a second answer
     to a question already answered. */
  .qc-global-reset {{
    position: fixed;
    left: 76px;
    bottom: 76px;
    z-index: 10000;
    display: none;
    align-items: center;
    height: 44px;
    padding: 0 16px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--wash-3);
    box-shadow: var(--shadow);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 13px;
    color: var(--ink-secondary);
    cursor: pointer;
    user-select: none;
  }}
  .qc-global-reset--visible {{ display: flex; }}
  .qc-global-reset:hover {{ color: var(--ink-primary); background: var(--wash-1); }}
  .qc-hide-readout .qc-readout {{ display: none; }}

  /* ---- Narrow viewports (phone / small tablet) -------------------------
     Everything above is sized for a 1188px card with room to spare. The
     charts themselves already cope at any width (_CHART_CONFIG sets
     responsive:true, and only their HEIGHT is fixed in the figures), so
     what actually breaks below ~820px is the chrome around them: rows
     built to sit side by side, padding measured against a wide card, and
     a nowrap orders table with seven columns. Each rule below is one of
     those, not a general shrink. */
  @media (max-width: 820px) {{
    body {{
      /* The 88px top gutter exists to clear .header-logo, which is
         absolutely positioned above the header card -- it shrinks with the
         logo below rather than on its own. Side padding drops to a thin
         margin so the card keeps as much of a narrow screen as it can. */
      padding: 58px 10px 40px 10px;
    }}
    .card {{ padding: 16px 14px; border-radius: 16px; }}
    .card.qc-section--collapsed {{ padding-top: 12px; padding-bottom: 12px; }}
    .header-card {{ padding: 18px 16px 30px; }}
    .header-logo {{ height: 26px; margin-bottom: 12px; }}
    /* .header-performance reserves min-width:220px on one flex row with the
       headline; at 390px that left the headline ~110px and wrapped it to
       four or five lines. Stacked, each gets the full width instead. */
    .header-row {{ flex-direction: column; align-items: stretch; gap: 16px; }}
    .header-performance {{ align-items: flex-start; min-width: 0; }}
    /* Was a 1px-wide column rule between two side-by-side blocks; with the
       row stacked it has to turn 90 degrees to still separate them. */
    .header-divider {{ width: auto; height: 1px; align-self: stretch; }}
    .header-headline {{ font-size: 22px; }}
    .header-perf-value {{ font-size: 27px; }}
    .header-generated-tag {{ right: 16px; }}
    /* Title and chart controls (zoom, Line/Candles, date jump) share one
       row on desktop. The controls alone are wider than a phone screen, so
       they wrap onto their own line under the title instead of squeezing
       the title out. */
    /* Wrapping the header alone only moves the controls to their own line
       as a single block -- that block is itself ~310px of Lines/Candles +
       Day/Week/Month, so it also has to be allowed to break internally or
       it sets a floor under how narrow the page can be. */
    .qc-card-header {{ flex-wrap: wrap; }}
    .qc-card-header-controls {{ flex-wrap: wrap; row-gap: 8px; }}
    .qc-accordion-item {{ padding: 12px 12px 14px; }}
    /* Seven nowrap columns will not fit, and the alternative (letting them
       wrap) turns each order into an unreadable ragged block. Scrolling the
       table sideways inside the card keeps rows intact and keeps the page
       itself scrolling vertically. overflow-y stays hidden so the rounded
       corner clip these wrappers exist for still holds. */
    .qc-orders-wrap, .table-wrap {{
      overflow-x: auto;
      overflow-y: hidden;
      -webkit-overflow-scrolling: touch;
    }}
    /* The Description pipeline is the one thing on the page that would not
       fit even after everything above: .qc-allocation-name is nowrap and
       the Then column carries a whole sentence, so the table's min-content
       width came to 407px inside a 343px card. A table cannot be clipped
       the way a block can, so mobile Safari resolved it the only way it
       can -- by widening the layout viewport to 432px and scaling the
       whole page down to fit the screen. That page-wide shrink is the
       "everything is still slightly too small" symptom, and it is caused
       entirely here: letting the State name wrap collapses the min-content
       width back under the card and the viewport stays honest at 393. */
    .qc-allocation-name {{ white-space: normal; }}
    /* A pick list renders as one unbreakable token ("TQQQ/TECL/SOXL/SPXL"),
       which normal wrapping cannot split -- on the narrowest screens that
       single word is wider than the column. */
    .qc-allocation-pick {{ overflow-wrap: anywhere; }}
    .qc-allocation-table {{ font-size: 12px; }}
    .qc-allocation-table th, .qc-allocation-table td {{ padding-right: 6px; }}
    /* Safety net: a future pipeline row with an unbreakable long token
       would otherwise re-trigger the page-wide shrink described above. */
    .qc-allocation-pipeline {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
    /* Each readout leg is one nowrap line with overflow:hidden, so at this
       width the tail of it (benchmark value, P&L) was clipped off rather
       than wrapped -- "S&P 24,44" with the rest of the number gone. The
       fixed per-kind heights above stay as they are (they exist to stop the
       box jittering as you drag along the series); smaller type is what
       buys back the ~30px the line was over. */
    .qc-readout {{ font-size: 11px; padding: 6px 10px; }}
    /* On desktop these float in the empty gutter beside a centered 1188px
       card. At this width the card is the whole screen, so bottom-LEFT is
       directly on top of the first characters of every wrapped line behind
       them. The ragged right edge of wrapped text is the emptiest part of
       a narrow page, so they move there -- and stack vertically rather than
       sitting side by side, which is what they do on desktop but will not
       fit beside each other here. */
    .qc-settings-gear {{ left: auto; right: 14px; }}
    .qc-datejump--global {{ left: auto; right: 14px; }}
    .qc-global-reset {{ left: auto; right: 14px; bottom: 128px; }}
    /* Both popovers open from buttons that just moved to the right edge,
       so they have to hang off that edge too or they would point at
       nothing. The settings panel spans the screen (minus a margin)
       instead of keeping its fixed 240px, which reads better here. */
    .qc-settings-popover {{ left: 12px; right: 12px; width: auto; bottom: 186px; }}
    .qc-datejump--global .qc-datejump-popover {{ left: auto; right: 0; }}
  }}

  /* ---- Touch input ------------------------------------------------------
     Keyed off the input device rather than width: a coarse pointer has no
     hover state to reveal affordances with and needs bigger targets, and
     that is true of a touch tablet at 1024px too. */
  @media (hover: none) and (pointer: coarse) {{
    /* ~28px and ~24px are comfortable mouse targets and awkward finger
       ones; these clear Apple's 44pt guidance once their padding counts. */
    .qc-zoom-btn {{ min-width: 36px; height: 36px; }}
    .qc-view-btn, .qc-equity-view-btn, .qc-equity-period-btn {{ height: 34px; padding: 0 14px; }}
    .qc-pager-btn {{ min-width: 34px; height: 34px; }}
    .qc-chart-card {{
      /* The press-and-hold readout is driven by Pointer Events, which do
         reach touch -- but iOS fires its own long-press callout (copy /
         share sheet) over the same gesture and swallows it. */
      -webkit-touch-callout: none;
      /* pan-y, not none: the browser keeps vertical scrolling, so a chart
         taller than half the screen is still something you can scroll past,
         while horizontal gestures and stationary presses are left to the
         chart's own handlers. touch-action:none here would trap the page. */
      touch-action: pan-y;
    }}
    /* :hover latches on touch -- a tapped row would otherwise stay
       highlighted afterwards as if it were selected. */
    .qc-orders-table tbody tr:hover {{ background: transparent; }}
    /* These float bottom-left, where the iOS home indicator sits. */
    .qc-settings-gear {{ bottom: calc(24px + env(safe-area-inset-bottom)); }}
    .qc-datejump--global {{ bottom: calc(76px + env(safe-area-inset-bottom)); }}
    .qc-global-reset {{ bottom: calc(76px + env(safe-area-inset-bottom)); }}
    .qc-settings-popover {{ bottom: calc(130px + env(safe-area-inset-bottom)); }}
  }}
</style>
</head>
<body>
<script>{plotlyjs}</script>
{cards}
<div class="qc-tooltip" id="qc-tooltip"></div>
<div class="qc-crosshair" id="qc-crosshair"></div>
<div class="qc-crosshair-h" id="qc-crosshair-h"></div>
<div class="qc-axis-badge" id="qc-axis-badge-x"></div>
<div class="qc-axis-badge" id="qc-axis-badge-y"></div>
<div class="qc-milestone-vline" id="qc-milestone-vline"></div>
<div class="qc-stopline" id="qc-stopline"></div>
<div class="qc-axis-badge-stop" id="qc-axis-badge-stop"></div>
<div class="qc-entryline" id="qc-entryline"></div>
<div class="qc-axis-badge-entry" id="qc-axis-badge-entry"></div>
<svg class="qc-trade-overlay" id="qc-trade-overlay">
  <defs><clipPath id="qc-trade-clip"><rect id="qc-trade-clip-rect" x="0" y="0" width="0" height="0"></rect></clipPath></defs>
  <g clip-path="url(#qc-trade-clip)">
    <line class="qc-trade-guide" id="qc-trade-guide"></line>
    <line class="qc-trade-link" id="qc-trade-link"></line>
    <circle class="qc-trade-dot" id="qc-trade-dot-entry" r="3.2"></circle>
    <circle class="qc-trade-dot" id="qc-trade-dot-exit" r="3.2"></circle>
  </g>
</svg>
<div class="qc-trade-pill" id="qc-trade-pill"></div>
{global_datejump}
<div class="qc-settings-gear" id="qc-settings-gear" title="Settings">&#9881;</div>
<div class="qc-settings-popover" id="qc-settings-popover">
  <div class="qc-settings-title">Appearance</div>
  <div class="qc-appearance-toggle" id="qc-appearance-toggle">
    <span class="qc-appearance-btn" data-appearance="light" title="Light">&#9728;</span>
    <span class="qc-appearance-btn qc-appearance-btn--text" data-appearance="system" title="Match system setting">Auto</span>
    <span class="qc-appearance-btn" data-appearance="dark" title="Dark">&#9790;</span>
  </div>
  <div class="qc-settings-title" style="margin-top:14px;">Hover Info</div>
  <label class="qc-settings-check">
    <input type="checkbox" id="qc-toggle-readout">
    <span>Info bar (above chart)</span>
  </label>
  <label class="qc-settings-check">
    <input type="checkbox" id="qc-toggle-bubble">
    <span>Floating tooltip</span>
  </label>
  <div class="qc-settings-title" style="margin-top:14px;">Equity Chart</div>
  <label class="qc-settings-check">
    <input type="checkbox" id="qc-toggle-equity-actions">
    <span>Buy/sell action markers</span>
  </label>
</div>
<script>window.QC_THEME_DATA = {theme_data};</script>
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
  // ---- Appearance: Light / Dark / System (see .qc-settings-gear/-popover)
  // Runs FIRST, before anything else in this script, to correct every
  // chart's colors before the page is ever revealed -- each chart's own
  // <script> tag (auto-generated by Plotly.py's fig.to_html()) already ran
  // once in light mode by the time this tag executes further down the page,
  // but body starts visibility:hidden (see its CSS) specifically so that
  // never becomes visible; applyAppearance's last step flips it back on,
  // once every chart has already been corrected. The page's own CSS (cards,
  // header, tooltip, etc.) reacts to the [data-theme] attribute set below
  // with no JS involved at all -- only the Plotly figures themselves need
  // this, since Plotly bakes color values into each one's own JSON rather
  // than reading them from CSS.
  var THEME_KEY = "qc-appearance";
  // Declared here (not down by hideOverlays/entryAt, its original spot) --
  // applyChartsForTheme's readout-refresh loop below reads it on the very
  // FIRST applyAppearance() call at page load, which runs well before this
  // script ever reaches attach()/the pointer-event wiring further down; a
  // `var` only gets its [] assignment when execution actually reaches that
  // line, so leaving the assignment down there left `charts` genuinely
  // undefined at the time applyChartsForTheme's forEach ran, throwing and
  // aborting the whole IIFE before it ever reached the qc-ready reveal --
  // confirmed as the cause of the page staying blank/invisible.
  var charts = [];

  function storedAppearance() {
    try { return window.localStorage.getItem(THEME_KEY) || "system"; } catch (e) { return "system"; }
  }

  // The readout box (.qc-readout) is the default hover-info surface now;
  // the floating .qc-tooltip bubble it replaced stays fully wired up (see
  // render() below), just off by default -- either can be switched back on
  // independently from the settings popover (see the Hover Info section
  // there). Bare boolean localStorage flags, not baked into THEME_KEY's own
  // "light"/"dark"/"system" values, since these two are unrelated to
  // appearance and each toggles on its own.
  function readoutEnabled() {
    try { return window.localStorage.getItem("qc-show-readout") !== "0"; } catch (e) { return true; }
  }
  function bubbleEnabled() {
    try { return window.localStorage.getItem("qc-show-bubble") === "1"; } catch (e) { return false; }
  }
  // On by default, like the readout box -- see applyEquityActionsSetting
  // for how this both hides the Action marker trace itself and blanks the
  // readout bar's event/holding line (computeLinesReadout's withEvent arg).
  function equityActionsEnabled() {
    try { return window.localStorage.getItem("qc-show-equity-actions") !== "0"; } catch (e) { return true; }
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
      var fig = byId[divId];
      // Preserve the user's current Line/Candles toggle -- the embedded
      // theme JSON only carries each trace's ORIGINAL default visibility
      // from when the figure was first built, not whatever's since been
      // toggled interactively (see the Line/Candles wiring further down).
      if (gd.data) {
        var visibleByName = {};
        gd.data.forEach(function (t) { if (typeof t.name === "string") visibleByName[t.name] = t.visible; });
        fig.data.forEach(function (t) {
          if (typeof t.name === "string" && t.name in visibleByName) t.visible = visibleByName[t.name];
        });
      }
      // Preserve the user's current zoom/pan -- Plotly.react resets an
      // axis to autorange whenever the incoming layout doesn't specify an
      // explicit range, which would otherwise silently undo any zoom that
      // was active before toggling themes.
      if (gd._fullLayout) {
        ["xaxis", "yaxis"].forEach(function (axis) {
          var current = gd._fullLayout[axis];
          if (current && current.range) {
            fig.layout[axis] = fig.layout[axis] || {};
            fig.layout[axis].range = current.range.slice();
            fig.layout[axis].autorange = false;
          }
        });
      }
      Plotly.react(gd, fig.data, fig.layout);
      // Table cards' declared height is a guess corrected after the fact
      // by measuring real rendered content (see fitTableHeight below) --
      // re-run it after a theme swap in case anything shifted.
      if (divId.indexOf("qc-table-") === 0) fitTableHeight(gd);
    });
    // The readout box's dot/line colors are baked into each Plotly trace's
    // own JSON per-theme (same as every chart color), not driven by a CSS
    // var the way its TEXT is -- Plotly.react above just swapped those in,
    // so re-render whatever bar was already showing (or the default last
    // bar, pre-first-hover) to pick the new colors up immediately rather
    // than leaving them stale until the next hover.
    charts.forEach(function (entry) {
      if (!entry.readoutEl) return;
      if (entry.lastReadoutIdx === null) renderReadoutDefault(entry);
      else renderReadoutAt(entry, entry.lastReadoutIdx);
    });
  }

  function applyAppearance(appearance) {
    var theme = resolveTheme(appearance);
    document.documentElement.setAttribute("data-theme", theme);
    applyChartsForTheme(theme);
    document.querySelectorAll(".qc-appearance-btn").forEach(function (btn) {
      btn.classList.toggle("qc-appearance-btn--active", btn.getAttribute("data-appearance") === appearance);
    });
    // Reveals the page (see body's visibility:hidden default) -- first call
    // happens synchronously below, right after every chart has just been
    // corrected to the resolved theme, so nothing pre-correction is ever
    // actually shown on screen. A no-op class-add on every later call (the
    // appearance-toggle click / OS-preference-change listeners further down).
    var wasHidden = !document.documentElement.classList.contains("qc-ready");
    document.documentElement.classList.add("qc-ready");
    if (wasHidden) {
      // Confirmed by hand: a chart's shape/annotation layer (the RSI
      // reference lines) can come out missing specifically from THIS first
      // correction, the one that runs while the page is still
      // visibility:hidden -- every later correction (any manual Light/
      // Dark/System click, which by definition only ever runs once the
      // page is already visible) draws them correctly, on the very same
      // `gd`, every time. So re-run the correction once more, deferred via
      // a double requestAnimationFrame (the standard way to wait for a
      // real completed paint, not just "before the next one") so it lands
      // after the browser has actually painted the just-revealed page --
      // reproducing that same already-visible condition automatically
      // instead of requiring a real click.
      requestAnimationFrame(function () {
        requestAnimationFrame(function () { applyChartsForTheme(theme); });
      });
    }
  }

  applyAppearance(storedAppearance());

  // Live-follow the OS setting while "system" is selected, so flipping the
  // OS theme updates the report without needing a reload.
  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () {
      if (storedAppearance() === "system") applyAppearance("system");
    });
  }

  document.querySelectorAll(".qc-appearance-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var appearance = btn.getAttribute("data-appearance");
      try { window.localStorage.setItem(THEME_KEY, appearance); } catch (e) { /* private browsing, etc. */ }
      applyAppearance(appearance);
    });
  });

  var settingsGear = document.getElementById("qc-settings-gear");
  var settingsPopover = document.getElementById("qc-settings-popover");
  function closeSettingsPopover() {
    settingsPopover.classList.remove("qc-settings-popover--open");
  }
  settingsGear.addEventListener("click", function (e) {
    e.stopPropagation();
    // This popover and the global jump picker occupy the same corner and
    // overlap each other, so only one of the two is ever open. closeDateJumps
    // is declared further down but hoisted, and this only ever runs on a
    // click, long after the whole script has been evaluated.
    closeDateJumps();
    settingsPopover.classList.toggle("qc-settings-popover--open");
  });
  document.addEventListener("click", function (e) {
    if (settingsPopover.classList.contains("qc-settings-popover--open")
        && !settingsPopover.contains(e.target) && e.target !== settingsGear) {
      settingsPopover.classList.remove("qc-settings-popover--open");
    }
  });

  // Readout box: CSS-driven (one class covers every card's own .qc-readout
  // at once). Bubble: nothing to toggle here beyond the checkbox's own
  // state -- render() below reads bubbleEnabled() fresh on every hover, so
  // there's no separate "apply" step needed for it the way the readout's
  // display:none swap needs one.
  function applyHoverInfoSettings() {
    document.documentElement.classList.toggle("qc-hide-readout", !readoutEnabled());
    var cbReadout = document.getElementById("qc-toggle-readout");
    var cbBubble = document.getElementById("qc-toggle-bubble");
    if (cbReadout) cbReadout.checked = readoutEnabled();
    if (cbBubble) cbBubble.checked = bubbleEnabled();
  }
  applyHoverInfoSettings();
  var toggleReadoutEl = document.getElementById("qc-toggle-readout");
  if (toggleReadoutEl) {
    toggleReadoutEl.addEventListener("change", function () {
      try { window.localStorage.setItem("qc-show-readout", toggleReadoutEl.checked ? "1" : "0"); } catch (e) {}
      applyHoverInfoSettings();
    });
  }
  var toggleBubbleEl = document.getElementById("qc-toggle-bubble");
  if (toggleBubbleEl) {
    toggleBubbleEl.addEventListener("change", function () {
      try { window.localStorage.setItem("qc-show-bubble", toggleBubbleEl.checked ? "1" : "0"); } catch (e) {}
      applyHoverInfoSettings();
    });
  }

  // Equity's Action markers (see _add_equity_action_markers) + the readout
  // bar's matching event/holding line (computeLinesReadout's withEvent arg,
  // read fresh on every hover -- no re-render needed for THAT half; only
  // the currently-displayed bar needs one immediately below, same as
  // applyChartsForTheme already does after a theme swap). The Action
  // trace's own visibility survives a later theme switch for free -- see
  // applyChartsForTheme's visibleByName preservation, which is already
  // generic across every trace, not just Line/Candles.
  function applyEquityActionsSetting() {
    var enabled = equityActionsEnabled();
    var cbActions = document.getElementById("qc-toggle-equity-actions");
    if (cbActions) cbActions.checked = enabled;
    document.querySelectorAll(".plotly-graph-div").forEach(function (gd) {
      if (!gd.data) return;
      // Skip while Candles view is active (any candlestick trace currently
      // visible, see _add_equity_candles) -- that view is meant to show
      // JUST candles, so the Action trace stays forced-hidden regardless
      // of this setting until the Lines/Candles toggle switches back,
      // which already applies equityActionsEnabled() itself at that point.
      var actionIdx = -1, inCandlesView = false;
      gd.data.forEach(function (t, i) {
        if (t.name === "Action") actionIdx = i;
        if (t.type === "candlestick" && t.visible !== false) inCandlesView = true;
      });
      if (actionIdx < 0 || inCandlesView) return;
      Plotly.restyle(gd, { visible: enabled }, [actionIdx]);
    });
    charts.forEach(function (entry) {
      if (!entry.readoutEl || entry.readoutKind !== "lines-event") return;
      if (entry.lastReadoutIdx === null) renderReadoutDefault(entry);
      else renderReadoutAt(entry, entry.lastReadoutIdx);
    });
  }
  applyEquityActionsSetting();
  var toggleEquityActionsEl = document.getElementById("qc-toggle-equity-actions");
  if (toggleEquityActionsEl) {
    toggleEquityActionsEl.addEventListener("change", function () {
      try {
        window.localStorage.setItem("qc-show-equity-actions", toggleEquityActionsEl.checked ? "1" : "0");
      } catch (e) {}
      applyEquityActionsSetting();
    });
  }

  var tooltip = document.getElementById("qc-tooltip");
  var crosshair = document.getElementById("qc-crosshair");
  var crosshairH = document.getElementById("qc-crosshair-h");
  var axisBadgeX = document.getElementById("qc-axis-badge-x");
  var axisBadgeY = document.getElementById("qc-axis-badge-y");
  var milestoneVLine = document.getElementById("qc-milestone-vline");
  var stopLine = document.getElementById("qc-stopline");
  var axisBadgeStop = document.getElementById("qc-axis-badge-stop");
  var entryLine = document.getElementById("qc-entryline");
  var axisBadgeEntry = document.getElementById("qc-axis-badge-entry");
  var tradeOverlay = document.getElementById("qc-trade-overlay");
  var tradeClipRect = document.getElementById("qc-trade-clip-rect");
  var tradeLinkEl = document.getElementById("qc-trade-link");
  var tradeGuideEl = document.getElementById("qc-trade-guide");
  var tradeDotEntry = document.getElementById("qc-trade-dot-entry");
  var tradeDotExit = document.getElementById("qc-trade-dot-exit");
  var tradePill = document.getElementById("qc-trade-pill");
  var SPIKE_FAINT = "var(--spike-faint)";
  var SPIKE_PRESSED = "var(--spike-pressed)";
  // Mirrors _MARKER_GLYPHS in the Python side (used for the chart legend) so
  // the tooltip's marker rows read the same shape as the marker they refer to,
  // instead of a plain dot that doesn't distinguish buy from sell.
  var MARKER_GLYPHS = { "arrow-up": "▲", "arrow-down": "▼", "x": "✕", "diamond": "◆", "circle-open": "<b>i</b>" };

  function fmtValue(value, spec) {
    if (value === null || value === undefined || isNaN(value)) return "N/A";
    if (spec === ".2%") return (value * 100).toFixed(2) + "%";
    var fixed = Number(value).toFixed(2);
    var parts = fixed.split(".");
    parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    return parts.join(".");
  }

  // ---- fixed-size readout (.qc-readout) formatting -- deliberately its OWN
  // helpers, not reusing fmtDate/buildRows's conventions, since the readout
  // box has its own explicit format requirements (D MMM 'YY dates, trailing-
  // currency "N.NN$" for money, bold-letter OHLC) that the floating .qc-tooltip
  // bubble (left exactly as it was) doesn't share.
  var RO_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  var RO_WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  function fmtReadoutDate(ms) {
    var d = new Date(ms);
    return RO_WEEKDAYS[d.getUTCDay()] + " " + d.getUTCDate() + " " + RO_MONTHS[d.getUTCMonth()] +
      " '" + String(d.getUTCFullYear()).slice(-2);
  }
  function fmtCur(v) { return fmtValue(v, null) + "$"; }
  function fmtMoney(v) { return (v >= 0 ? "+" : "-") + fmtValue(Math.abs(v), null) + "$"; }
  function fmtShares(n) { return n.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }); }
  function roEsc(t) { return String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;"); }
  // Reason strings (Signals.buy_reason/sell_reason, see tactical_allocation.py
  // and engine.py's own stop-loss/trailing-stop explanations) quote the
  // matched state/rule name in real single-quotes -- highlighted the same
  // way a Buy/Sell marker's OWN hovertext already does, just built fresh here
  // since the readout box formats everything independently of hover_entry/
  // hover_exit's pre-rendered HTML (see meta.trades' raw fields below).
  function readoutStyleReason(t) {
    return roEsc(t || "").replace(/&#39;([^&]*)&#39;|'([^']*)'/, function (m, a, b) {
      return "<em>&lsquo;" + (a || b) + "&rsquo;</em>";
    });
  }
  // Colors match the SAME markers already drawn on the Price chart itself
  // (see _add_trade_markers/legend_items in equity.py) -- trailing-stop's
  // categorical-4 purple in particular, so the readout never introduces a
  // color the chart doesn't already use for the exact same thing.
  var RO_EVENT_META = {
    buy: { glyph: "▲", label: "Buy", colorVar: "--buy-color" },
    signal: { glyph: "▼", label: "Sell · signal", colorVar: "--sell-color" },
    stop_loss: { glyph: "✕", label: "Sell · stop-loss", colorVar: "--status-critical" },
    trailing_stop: { glyph: "◆", label: "Sell · trailing-stop", colorVar: "--categorical-4" },
  };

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

  function ohlcCache(trace) {
    if (!trace.__qcOhlc) {
      trace.__qcOhlc = {
        open: decodeArray(trace.open), high: decodeArray(trace.high),
        low: decodeArray(trace.low), close: decodeArray(trace.close),
      };
    }
    return trace.__qcOhlc;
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

  var DAY_NAMES = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  // X-axis crosshair badge format -- deliberately terser than fmtDate's
  // tooltip-header date (e.g. "Wed 1 Jun '26"), since this sits in a small
  // fixed rectangle right under the axis rather than a tooltip with room to
  // spare.
  function fmtAxisDate(ms) {
    var d = new Date(ms);
    var year = String(d.getUTCFullYear()).slice(-2);
    return DAY_NAMES[d.getUTCDay()] + " " + d.getUTCDate() + " " + MONTH_NAMES[d.getUTCMonth()] + " '" + year;
  }

  // Pixel band (viewport-relative, [top, bottom]) that a given y-axis's own
  // row actually occupies -- row 1 (e.g. price) spans domain [0,1] on a
  // plain single-row chart (no secondary indicator row), so this is a
  // no-op there (band == the whole plot area, matching every chart before
  // subplots existed). Only a chart WITH a row-2 oscillator (see
  // _price_figure) has a yaxis.domain narrower than [0,1].
  function axisBandPx(fl, axisKey, plotTopPx) {
    var axis = fl[axisKey];
    var domain = (axis && axis.domain) || [0, 1];
    return [plotTopPx + (1 - domain[1]) * fl._size.h, plotTopPx + (1 - domain[0]) * fl._size.h];
  }

  // Which y-axis object a given viewport Y sits over -- row 1 (price) unless
  // there's a row-2 oscillator (yaxis2) AND the cursor is below row 1's own
  // band. Used by the plain-hover Y badge below to show the right axis's
  // value/format (e.g. a $ price vs a plain 0-100 RSI reading) instead of
  // always assuming there's only one axis, the case before subplots existed.
  function axisForClientY(fl, clientY, plotTopPx) {
    if (!fl.yaxis2) return fl.yaxis;
    var band = axisBandPx(fl, "yaxis", plotTopPx);
    return (clientY >= band[0] && clientY <= band[1]) ? fl.yaxis : fl.yaxis2;
  }

  // Y-axis crosshair badge format -- the axis itself may be set to a percent
  // tickformat (e.g. Drawdown's ".0%"), which fmtValue alone doesn't know
  // about (it only sees a trace's own value_format, not the axis). Falls
  // back to fmtValue's plain comma-grouped decimal, prefixed with whatever
  // tickprefix that axis itself uses (e.g. "$" on Price/Equity, see
  // _price_figure/_equity_figure) so the badge reads the same unit as the
  // axis's own native tick labels instead of a separate static marker.
  function fmtAxisValue(value, yaxis) {
    var tickformat = (yaxis && yaxis.tickformat) || "";
    var pctMatch = tickformat.match(/\.(\d+)%/);
    if (pctMatch) return (value * 100).toFixed(Number(pctMatch[1])) + "%";
    var prefix = (yaxis && yaxis.tickprefix) || "";
    return prefix + fmtValue(value, null);
  }

  // The entry->exit span behind whichever Buy/Sell marker is under the
  // cursor, in the two shapes the two charts carry it:
  //   Price  -- the marker trace's own meta.tradeIdx gives this point's
  //             position in the figure-level meta.trades list, where the
  //             window itself lives (see _add_trade_markers/_price_figure).
  //   Equity -- the Action trace's customdata carries a "link" object on each
  //             buy/sell leg of that date (see _add_equity_action_markers).
  //             A day that both sold and bought (a rotation) links the SELL:
  //             that's the leg with a finished result to show, and one line
  //             reads better than two crossing ones.
  // Both sides store bar POSITIONS, turned back into dates here off refXsMs
  // (the visible price/equity trace's own x values) rather than compared as
  // timestamps -- same reason meta.trades stores positions in the first place.
  function markerTradeLink(gd, trace, idx, refXsMs) {
    if (!refXsMs) return null;
    var link = null;
    var tradeIdx = trace.meta && trace.meta.tradeIdx;
    if (tradeIdx) {
      var meta = gd.layout && gd.layout.meta;
      var tr = meta && meta.trades && meta.trades[tradeIdx[idx]];
      if (tr) {
        link = {
          startIdx: tr.startIdx, endIdx: tr.endIdx, y0: tr.entryPrice, y1: tr.exitPrice,
          returnPercent: tr.returnPercent, symbol: null,
        };
      }
    } else if (Array.isArray(trace.customdata)) {
      // Milestone's customdata is a numeric array (often still Plotly's
      // encoded {dtype, bdata} blob, which isn't an Array at all) -- the
      // Array check plus the missing .sells/.buys below both leave it null.
      var cd = trace.customdata[idx];
      var legs = (cd && cd.sells && cd.sells.length) ? cd.sells : ((cd && cd.buys) || []);
      for (var i = 0; i < legs.length && !link; i++) link = legs[i].link || null;
    }
    if (!link) return null;
    // A still-open trade has no exit bar or price at all -- nothing to
    // connect to, so pressing its Buy marker simply draws no connector
    // (the stop/entry lines it already draws are unaffected).
    if (link.y0 === null || link.y0 === undefined) return null;
    if (link.y1 === null || link.y1 === undefined) return null;
    var x0 = refXsMs[link.startIdx], x1 = refXsMs[link.endIdx];
    if (x0 === undefined || x1 === undefined) return null;
    return {
      x0Ms: x0, y0: link.y0, x1Ms: x1, y1: link.y1,
      returnPercent: link.returnPercent, symbol: link.symbol || null,
    };
  }

  function setAttrs(el, attrs) {
    for (var key in attrs) el.setAttribute(key, attrs[key]);
  }

  function hideTradeLink() {
    tradeOverlay.style.opacity = "0";
    tradePill.style.opacity = "0";
  }

  // Press-and-hold on a Buy/Sell marker: a dotted diagonal from that trade's
  // exact ENTRY price to its exact EXIT price, over a fainter dotted
  // horizontal at the entry level for the diagonal to be read against, with
  // the trade's own percentage on a pill by the cursor.
  function showTradeLink(entry, link, rect, clientX, clientY) {
    var fl = entry.gd._fullLayout;
    var plotLeft = rect.left + fl._size.l, plotTop = rect.top + fl._size.t;
    var x0 = plotLeft + fl.xaxis.d2p(new Date(link.x0Ms));
    var x1 = plotLeft + fl.xaxis.d2p(new Date(link.x1Ms));
    // fl.yaxis is row 1 (price/equity) on every chart -- markers only ever
    // live there, never on a row-2 oscillator, so this needs none of
    // axisForClientY's which-row-is-the-cursor-over handling.
    var y0 = plotTop + fl.yaxis.d2p(link.y0);
    var y1 = plotTop + fl.yaxis.d2p(link.y1);
    var pct = link.returnPercent;
    var down = (pct !== null && pct !== undefined && pct < 0);
    var color = down ? "var(--trade-link-bad)" : "var(--trade-link-good)";
    // Clipped to the plot area: zoomed in far enough that one end of the
    // trade is off-screen, an unclipped viewport-sized overlay would
    // otherwise run its line out across the rest of the page.
    setAttrs(tradeClipRect, { x: plotLeft, y: plotTop, width: fl._size.w, height: fl._size.h });
    // Only across the trade's own span, not the full chart width -- it's the
    // baseline THIS move is measured from, not a standing price level (which
    // is what the full-width .qc-entryline already is, for the separate
    // press-on-a-Buy stop-loss overlay).
    setAttrs(tradeGuideEl, { x1: x0, y1: y0, x2: x1, y2: y0 });
    setAttrs(tradeLinkEl, { x1: x0, y1: y0, x2: x1, y2: y1 });
    tradeLinkEl.style.stroke = color;
    // Anchored at the exact entry/exit prices -- which is NOT where the
    // triangles sit, since those are padded clear of the bar's low/high so
    // they don't cover the candle (see MARKER_PAD_PERCENT). Without these
    // dots the line looks like it misses its own markers.
    setAttrs(tradeDotEntry, { cx: x0, cy: y0 });
    setAttrs(tradeDotExit, { cx: x1, cy: y1 });
    tradeDotEntry.style.fill = "var(--entry-line-color)";
    tradeDotExit.style.fill = color;
    tradeOverlay.style.opacity = "1";

    if (pct === null || pct === undefined || isNaN(pct)) {
      tradePill.style.opacity = "0";
      return;
    }
    tradePill.textContent = (link.symbol ? link.symbol + " " : "") +
      (pct >= 0 ? "+" : "") + pct.toFixed(1) + "%";
    tradePill.style.background = color;
    // Left of the cursor by default, where the floating bubble is not: that
    // one goes right-then-above (see the end of render()), and these two
    // showing the same percentage stacked on top of each other reads as a
    // rendering bug. Flips right only when the left edge is out of room.
    var flip = clientX < 170;
    tradePill.style.left = clientX + "px";
    tradePill.style.top = clientY + "px";
    tradePill.style.transform = flip
      ? "translate(0, -50%) translateX(16px)"
      : "translate(-100%, -50%) translateX(-16px)";
    tradePill.style.opacity = "1";
  }

  function computeRows(gd, clientX) {
    var fullLayout = gd._fullLayout;
    var xa = fullLayout.xaxis;
    var rect = gd.getBoundingClientRect();
    var plotPx = clientX - rect.left - fullLayout._size.l;
    var targetMs = toMs(xa.p2d(plotPx));
    // Figure-level meta (see _price_figure) -- undefined on the Equity/
    // Drawdown charts, so slopeTraces/trades below are simply empty there.
    var meta = gd.layout && gd.layout.meta;
    var slopeTraces = (meta && meta.slopeTraces) || [];
    var rows = [];
    var dateMs = null;
    // Bar POSITION (not a timestamp) of whichever trace is currently showing
    // this symbol's price -- the price line or the candlestick, exactly one
    // of which is visible at a time (see the Line/Candles toggle). Compared
    // directly against each trade's startIdx/endIdx (also bar positions, set
    // in _price_figure) to decide "is this bar inside an open trade" without
    // ever needing dates/ms to agree between Python and however Plotly
    // serialized them.
    var priceIdx = null, priceValue = null;
    // Any visible "Sell*" marker (signal/stop-loss/trailing-stop) within the
    // proximity window below already has its own gain%/profit line built
    // into its hovertext (see hover_exit) -- showing the separate "Unrealized P&L"
    // section too would just repeat the same two numbers right next to it.
    var sawSellMarker = false;
    // Set when a "Milestone" or "Buy" marker (with a fixed stop-loss configured)
    // is in range -- drives the press-and-hold soft-red stop-price line +
    // vertical guide (see render()). Same mechanism either way: a
    // milestone-based trailing stop's current level, or a trade's fixed
    // initial stop.
    var stopInfo = null;
    // x values of the first visible NON-marker trace: the price line, the
    // candlestick once Candles is on, or Equity's own strategy line. That's
    // the same index meta.trades' (and the Action legs' link) startIdx/endIdx
    // are positions into, so it's what turns a trade's entry/exit bar back
    // into a date -- see markerTradeLink.
    var refXsMs = null;
    // The trade whose entry->exit connector a press should draw, set whenever
    // the cursor is on/near a Buy or Sell marker.
    var tradeLink = null;
    gd.data.forEach(function (trace) {
      // Toggled off by the Line/Candles view switch (see viewToggle) --
      // Plotly still keeps a visible:false trace in gd.data, just doesn't
      // draw it, so it has to be explicitly skipped here too.
      if (trace.visible === false) return;
      if (!trace.x || !trace.x.length) return;
      var xsMs = xMsCache(trace);
      var idx = nearestIndex(xsMs, targetMs);
      if (dateMs === null) dateMs = xsMs[idx];
      if (refXsMs === null && !(trace.mode && trace.mode.indexOf("markers") !== -1)) refXsMs = xsMs;
      if (trace.type === "candlestick") {
        var ohlc = ohlcCache(trace);
        priceIdx = idx;
        priceValue = ohlc.close[idx];
        rows.push({
          ohlc: true,
          color: ohlc.close[idx] >= ohlc.open[idx] ? "var(--status-good)" : "var(--status-critical)",
          name: trace.name,
          open: ohlc.open[idx], high: ohlc.high[idx], low: ohlc.low[idx], close: ohlc.close[idx],
          format: trace.meta,
        });
      } else if (trace.mode && trace.mode.indexOf("markers") !== -1) {
        // A pixel-distance cutoff here is scale-dependent -- fine zoomed in,
        // but on a fully-zoomed-out multi-decade chart 20px can span months,
        // pulling in a buy/sell that's nowhere near the hovered date. A fixed
        // calendar-day window stays meaningful at any zoom level.
        var distDays = Math.abs(xsMs[idx] - targetMs) / 86400000;
        if (distDays > 2) return;
        // Later traces win, and the Sell traces are all added after Buy (see
        // _add_trade_markers) -- so a bar that both closed one trade and
        // opened the next links the CLOSED one, the trade with a finished
        // percentage to show.
        var link = markerTradeLink(gd, trace, idx, refXsMs);
        if (link) tradeLink = link;
        if (typeof trace.name === "string" && trace.name.slice(0, 4) === "Sell") sawSellMarker = true;
        if ((trace.name === "Milestone" || trace.name === "Buy") && trace.customdata) {
          var stopLevel = decodeArray(trace.customdata)[idx];
          if (stopLevel !== null && stopLevel !== undefined && !isNaN(stopLevel)) {
            stopInfo = { dateMs: xsMs[idx], stopLevel: stopLevel };
          }
        }
        // marker.color is a single hex string on every OTHER marker trace
        // (Buy/Sell/Milestone all use one fixed color) but a per-POINT
        // array on the Equity chart's Action marker (see
        // _add_equity_action_markers -- buy/sell/rotation each get their
        // own color on the same trace) -- Array.isArray here picks out the
        // right single point's color either way, rather than silently
        // stringifying the whole array into an invalid multi-value CSS
        // color on anything past the very first point.
        var markerColor = trace.marker && trace.marker.color;
        rows.push({
          marker: true,
          symbol: (trace.marker && trace.marker.symbol) || "circle",
          color: (Array.isArray(markerColor) ? markerColor[idx] : markerColor) || "#898781",
          text: (trace.hovertext && trace.hovertext[idx]) || "",
        });
      } else {
        var ys = yCache(trace);
        var value = ys[idx];
        if (typeof trace.name === "string" && trace.name.slice(-6) === " price") {
          priceIdx = idx;
          priceValue = value;
        }
        var row = {
          marker: false,
          color: (trace.line && trace.line.color) || "#898781",
          name: trace.name,
          value: value,
          format: trace.meta,
        };
        if (slopeTraces.indexOf(trace.name) !== -1 && idx > 0) {
          var prev = ys[idx - 1];
          if (prev !== null && prev !== undefined && !isNaN(prev) && !isNaN(value)) {
            row.slope = value - prev;
          }
        }
        rows.push(row);
      }
    });
    var tradeInfo = null;
    var trades = meta && meta.trades;
    // Same trade lookup serves two purposes: the existing Unrealized P&L
    // section (gated on !sawSellMarker, needs a valid current priceValue to
    // compute against) AND, independent of both those gates, stamping the
    // entry price onto stopInfo (if a Milestone/Buy marker is in range) so
    // render() can draw the entry-price reference line alongside the stop
    // line -- a trade covering this bar always has a real entryPrice
    // whether or not there's also a valid current price to compare it to.
    if (priceIdx !== null && trades && trades.length) {
      for (var i = 0; i < trades.length; i++) {
        var tr = trades[i];
        if (priceIdx >= tr.startIdx && priceIdx <= tr.endIdx) {
          if (!sawSellMarker && priceValue !== null && !isNaN(priceValue)) {
            tradeInfo = {
              gainPercent: (priceValue - tr.entryPrice) / tr.entryPrice * 100,
              profit: (priceValue - tr.entryPrice) * tr.shares,
            };
          }
          if (stopInfo) {
            stopInfo.entryPrice = tr.entryPrice;
          }
          break;
        }
      }
    }
    return { rows: rows, dateMs: dateMs, tradeInfo: tradeInfo, stopInfo: stopInfo, tradeLink: tradeLink };
  }

  function buildRows(result) {
    var html = "";
    if (result.dateMs !== null) {
      html += '<div class="qc-tooltip-date">' + fmtDate(result.dateMs) + "</div>";
    }
    result.rows.forEach(function (r) {
      if (r.marker) {
        var glyph = MARKER_GLYPHS[r.symbol] || "●";
        html += '<div class="qc-tooltip-row"><span class="qc-tooltip-dot" style="color:' + r.color +
          ';">' + glyph + "</span><span>" + r.text + "</span></div>";
      } else if (r.ohlc) {
        html += '<div class="qc-tooltip-row"><span class="qc-tooltip-swatch" style="background:' + r.color +
          ';"></span><span>O ' + fmtValue(r.open, r.format) + ' &nbsp;H ' + fmtValue(r.high, r.format) +
          ' &nbsp;L ' + fmtValue(r.low, r.format) + ' &nbsp;C <b>' + fmtValue(r.close, r.format) +
          "</b></span></div>";
      } else {
        var slopeHtml = "";
        if (r.slope !== undefined && r.slope !== null && !isNaN(r.slope)) {
          var slopeSign = r.slope >= 0 ? "+" : "-";
          slopeHtml = ' <span style="color:var(--ink-muted)">(slope ' + slopeSign +
            fmtValue(Math.abs(r.slope), r.format) + ")</span>";
        }
        html += '<div class="qc-tooltip-row"><span class="qc-tooltip-swatch" style="background:' + r.color +
          ';"></span><span>' + (r.name || "") + ": <b>" + fmtValue(r.value, r.format) + "</b>" + slopeHtml +
          "</span></div>";
      }
    });
    if (result.tradeInfo) {
      var ti = result.tradeInfo;
      var tradeColor = ti.gainPercent >= 0 ? "var(--status-good)" : "var(--status-critical)";
      var gainSign = ti.gainPercent >= 0 ? "+" : "";
      var profitSign = ti.profit >= 0 ? "+$" : "-$";
      html += '<div class="qc-tooltip-trade-header" style="margin-top:6px;">Unrealized P&amp;L</div>' +
        '<div class="qc-tooltip-row"><b style="color:' + tradeColor + '">' + gainSign +
        ti.gainPercent.toFixed(1) + '%</b>&nbsp;&nbsp;<b style="color:' + tradeColor + '">' + profitSign +
        fmtValue(Math.abs(ti.profit), null) + "</b></div>";
    }
    return html;
  }

  // ==================== fixed-size readout (.qc-readout) ====================
  // Independent data path from computeRows/buildRows above (which stay
  // exactly as they were, driving the floating .qc-tooltip bubble only) --
  // the readout needs OHLC regardless of the Line/Candles toggle (computeRows
  // skips the candlestick trace whenever it's the hidden one, since the
  // bubble should only ever describe what's currently on screen; this box's
  // whole point is a stable, always-on summary, so it reads the candlestick
  // trace's own data directly, visible or not) and raw trade fields (see
  // meta.trades' entryReason/exitPrice/exitType/exitReason/pnl/returnPercent
  // in _price_figure) rather than the bubble's own pre-rendered hover_entry/
  // hover_exit HTML strings, since it formats everything in its own style.

  function readoutOhlcTrace(gd) {
    for (var i = 0; i < gd.data.length; i++) {
      if (gd.data[i].type === "candlestick") return gd.data[i];
    }
    return null;
  }

  function readoutLineTraces(gd) {
    var out = [];
    for (var i = 0; i < gd.data.length; i++) {
      var t = gd.data[i];
      if (t.visible === false) continue;
      if (!t.mode || t.mode.indexOf("lines") === -1) continue;
      out.push(t);
    }
    return out;
  }

  function readoutIdxFromClientX(gd, clientX, xsMs) {
    var fullLayout = gd._fullLayout;
    var plotPx = clientX - gd.getBoundingClientRect().left - fullLayout._size.l;
    return nearestIndex(xsMs, toMs(fullLayout.xaxis.p2d(plotPx)));
  }

  // How wide THIS symbol's own O/H/L/C and indicator numbers actually get,
  // in character count -- computed once (attach() calls this, not the
  // per-hover render path) from this specific chart's own full data range,
  // not a single generic width sized for the worst case across every
  // possible symbol. A $5 ETF gets a noticeably denser box than a $700 one,
  // instead of both paying for room neither of them needs. Widths are set
  // as CSS custom properties (see --qc-num-w/--qc-ind-num-w in .qc-ro-num)
  // directly on this chart's own readout element, so different charts on
  // the same page size independently.
  function maxFormattedLen(values) {
    var max = 0;
    for (var i = 0; i < values.length; i++) {
      var v = values[i];
      if (v === null || v === undefined || isNaN(v)) continue;
      var len = fmtValue(v, null).length;
      if (len > max) max = len;
    }
    return max;
  }
  function sizeReadoutNumWidths(entry) {
    if (entry.readoutKind !== "price" || !entry.readoutEl) return;
    var ohlcTrace = readoutOhlcTrace(entry.gd);
    if (ohlcTrace) {
      var ohlc = ohlcCache(ohlcTrace);
      var maxLen = Math.max(
        maxFormattedLen(ohlc.open), maxFormattedLen(ohlc.high),
        maxFormattedLen(ohlc.low), maxFormattedLen(ohlc.close)
      );
      if (maxLen > 0) entry.readoutEl.style.setProperty("--qc-num-w", (maxLen + 0.3) + "ch");
    }
    var indMax = 0;
    entry.gd.data.forEach(function (trace) {
      if (trace.type === "candlestick") return;
      if (trace.mode && trace.mode.indexOf("markers") !== -1) return;
      if (typeof trace.name === "string" && trace.name.slice(-6) === " price") return;
      var len = maxFormattedLen(yCache(trace));
      if (len > indMax) indMax = len;
    });
    if (indMax > 0) entry.readoutEl.style.setProperty("--qc-ind-num-w", (indMax + 0.3) + "ch");
  }

  // Price-chart readout: OHLC + every still-visible indicator line (RSI/SMA/
  // etc., whatever the strategy configured -- see indicators_by_symbol/
  // secondary_indicators_by_symbol) + whichever trade EVENT (buy/sell) or
  // open position covers this exact bar.
  function computePriceReadout(gd, idx) {
    var ohlcTrace = readoutOhlcTrace(gd);
    if (!ohlcTrace) return null;
    var xsMs = xMsCache(ohlcTrace);
    if (idx < 0 || idx >= xsMs.length) return null;
    var ohlc = ohlcCache(ohlcTrace);

    var indicators = [];
    gd.data.forEach(function (trace) {
      if (trace.visible === false) return;
      if (trace.type === "candlestick") return;
      if (trace.mode && trace.mode.indexOf("markers") !== -1) return;
      if (typeof trace.name === "string" && trace.name.slice(-6) === " price") return;
      var v = yCache(trace)[idx];
      if (v === null || v === undefined || isNaN(v)) return;
      indicators.push({ name: trace.name, value: v, format: trace.meta });
    });

    var trades = (gd.layout && gd.layout.meta && gd.layout.meta.trades) || [];
    var event = null;
    trades.forEach(function (t) {
      if (idx === t.startIdx) event = { kind: "buy", trade: t };
      else if (t.exitPrice != null && idx === t.endIdx) event = { kind: t.exitType, trade: t };
    });
    var openTrade = null;
    if (!event) {
      trades.forEach(function (t) {
        var stillCoversIdx = idx > t.startIdx && idx <= t.endIdx && (t.exitPrice == null || idx < t.endIdx);
        if (stillCoversIdx) openTrade = t;
      });
    }

    return {
      dateMs: xsMs[idx],
      ohlc: { open: ohlc.open[idx], high: ohlc.high[idx], low: ohlc.low[idx], close: ohlc.close[idx] },
      indicators: indicators, event: event, openTrade: openTrade,
    };
  }

  // Equity/Drawdown readout: the strategy's own line (always traces[0], see
  // _equity_figure/_drawdown_figure) plus the S&P benchmark specifically if
  // one is configured (matched by "SPY" in its own label, e.g. "SPY: Buy &
  // Hold") -- showing EVERY benchmark read as too long/busy, but Strategy
  // alone dropped the one comparison point that actually matters most.
  // Falls back to Strategy alone when no SPY-labeled benchmark exists.
  function computeLinesReadout(gd, idx, withEvent) {
    var traces = readoutLineTraces(gd);
    if (!traces.length) return null;
    var strategyTrace = traces[0];
    var xsMs = xMsCache(strategyTrace);
    if (idx < 0 || idx >= xsMs.length) return null;
    var dateMs = xsMs[idx];
    var series = [{
      name: "Strategy", color: (strategyTrace.line && strategyTrace.line.color) || "#898781",
      value: yCache(strategyTrace)[idx], format: strategyTrace.meta,
    }];
    for (var i = 1; i < traces.length; i++) {
      if (typeof traces[i].name === "string" && traces[i].name.toUpperCase().indexOf("SPY") !== -1) {
        var spyTrace = traces[i];
        series.push({
          name: "S&P", color: (spyTrace.line && spyTrace.line.color) || "#898781",
          value: yCache(spyTrace)[idx], format: spyTrace.meta,
        });
        break;
      }
    }
    // event stays undefined (not null) when withEvent is false (Drawdown,
    // see readout_kind in to_html()) -- renderLinesReadout tells that
    // "this chart never shows an event line" apart from null's "it does,
    // just nothing happened on this exact bar" via that distinction.
    var event, holdings;
    if (withEvent) {
      event = null;
      for (var j = 0; j < gd.data.length; j++) {
        if (gd.data[j].name === "Action") {
          var actionTrace = gd.data[j];
          var actionXsMs = xMsCache(actionTrace);
          var aIdx = nearestIndex(actionXsMs, dateMs);
          // Exact-day match only (not the floating bubble's own 2-day
          // marker-proximity window) -- this line reads as "what happened
          // ON this bar," so hovering a day next to a real action must NOT
          // light it up, only landing on that action's own day should.
          if (aIdx >= 0 && actionXsMs[aIdx] === dateMs && actionTrace.customdata) {
            event = actionTrace.customdata[aIdx];
          }
          break;
        }
      }
      // Same trace, same idx -- strategyTrace.customdata is the per-date
      // holdings list built in _equity_holdings_customdata, aligned 1:1
      // with this trace's own x/y (unlike the Action trace's sparse dates,
      // no separate lookup needed).
      var cd = strategyTrace.customdata && strategyTrace.customdata[idx];
      holdings = (cd && cd.holdings) || [];
    }
    return { dateMs: dateMs, series: series, event: event, holdings: holdings };
  }

  function renderPriceReadout(el, data) {
    if (!data) { el.innerHTML = ""; return; }
    var o = data.ohlc;
    var dayColor = o.close >= o.open ? "var(--status-good)" : "var(--status-critical)";
    var indHtml = data.indicators.map(function (ind) {
      return "<b>" + roEsc(ind.name) + "</b> <span class=\"qc-ro-num\">" + fmtValue(ind.value, ind.format) + "</span>";
    }).join("");
    var line1 =
      '<span class="qc-ro-date">' + fmtReadoutDate(data.dateMs) + "</span>" +
      '<span class="qc-ro-daydot" style="background:' + dayColor + ';"></span>' +
      '<span class="qc-ro-ohlc"><b>O</b>&nbsp;<span class="qc-ro-num">' + fmtValue(o.open, null) + '</span>&nbsp;<b>H</b>&nbsp;<span class="qc-ro-num">' + fmtValue(o.high, null) +
      '</span>&nbsp;<b>L</b>&nbsp;<span class="qc-ro-num">' + fmtValue(o.low, null) + '</span>&nbsp;<b>C</b>&nbsp;<span class="qc-ro-num">' + fmtValue(o.close, null) + "</span></span>" +
      (indHtml ? '<span class="qc-ro-ind">' + indHtml + "</span>" : "");

    var line2;
    if (data.event) {
      var meta = RO_EVENT_META[data.event.kind];
      var t = data.event.trade;
      var isBuy = data.event.kind === "buy";
      var reasonTxt = isBuy ? t.entryReason : t.exitReason;
      var sharePrice = isBuy ? t.entryPrice : t.exitPrice;
      var resultHtml = "";
      if (!isBuy && t.returnPercent != null && t.pnl != null) {
        var pcolor = t.returnPercent >= 0 ? "var(--status-good)" : "var(--status-critical)";
        resultHtml = '<span class="qc-ro-result" style="color:' + pcolor + '">' +
          (t.returnPercent >= 0 ? "+" : "") + t.returnPercent.toFixed(1) + "%&nbsp;&nbsp;" + fmtMoney(t.pnl) + "</span>";
      }
      line2 =
        '<span class="qc-ro-ev" style="color:var(' + meta.colorVar + ');">' + meta.glyph + " " + meta.label + "</span>" +
        '<span class="qc-ro-reason">' + readoutStyleReason(reasonTxt) + "</span>" +
        '<span class="qc-ro-shares">' + fmtShares(t.shares) + " shares @ " + fmtCur(sharePrice) + "</span>" +
        resultHtml;
    } else if (data.openTrade) {
      var t2 = data.openTrade;
      var gainPercent = (o.close - t2.entryPrice) / t2.entryPrice * 100;
      var gainDollar = (o.close - t2.entryPrice) * t2.shares;
      var hcolor = gainPercent >= 0 ? "var(--status-good)" : "var(--status-critical)";
      line2 =
        '<span class="qc-ro-ev" style="color:var(--ink-muted);">● Holding</span>' +
        '<span class="qc-ro-result" style="color:' + hcolor + '">' +
        (gainPercent >= 0 ? "+" : "") + gainPercent.toFixed(1) + "%&nbsp;&nbsp;" + fmtMoney(gainDollar) + "</span>";
    } else {
      line2 = '<span class="qc-ro-empty">No trade event near this bar</span>';
    }
    el.innerHTML = '<div class="qc-ro-line">' + line1 + '</div><div class="qc-ro-line">' + line2 + "</div>";
  }

  function renderLinesReadout(el, data) {
    if (!data) { el.innerHTML = ""; return; }
    var symHtml = data.series.map(function (s) {
      return '<span class="qc-ro-sym"><span class="qc-ro-sym-dot" style="background:' + s.color + ';"></span>' +
        roEsc(s.name) + ' <b>' + fmtValue(s.value, s.format) + "</b></span>";
    }).join("");
    var dateAndSeriesHtml = '<span class="qc-ro-date">' + fmtReadoutDate(data.dateMs) + "</span>" + symHtml;
    // Drawdown (data.event === undefined, see computeLinesReadout) keeps the
    // exact original single-line markup/class -- unaffected by any of the
    // event-line work below, which only ever runs for Equity.
    if (data.event === undefined) {
      el.innerHTML = '<div class="qc-ro-lines">' + dateAndSeriesHtml + "</div>";
      return;
    }
    var ev = data.event;
    var line2, line3;
    var blank = '<span class="qc-ro-reason">&nbsp;</span>';
    if (ev && (ev.sells.length || ev.buys.length)) {
      var soldHtml = null, boughtHtml = null;
      if (ev.sells.length) {
        var s = ev.sells[0];
        var moreSells = ev.sells.length > 1 ? " +" + (ev.sells.length - 1) + " more" : "";
        var sColor = s.returnPercent >= 0 ? "var(--status-good)" : "var(--status-critical)";
        // Full row per event (glyph+label, reason, shares@price, result) --
        // same shape as renderPriceReadout's own line2, just split across
        // Sold/Bought instead of Price's single always-one-event bar.
        soldHtml =
          '<span class="qc-ro-ev" style="color:var(--sell-color);">&#9660; Sold ' + roEsc(s.symbol) + moreSells + "</span>" +
          '<span class="qc-ro-reason">' + readoutStyleReason(s.reason) + "</span>" +
          '<span class="qc-ro-shares">' + fmtShares(s.shares) + " shares @ " + fmtCur(s.price) + "</span>" +
          '<span class="qc-ro-result" style="color:' + sColor + '">' +
          (s.returnPercent >= 0 ? "+" : "") + s.returnPercent.toFixed(1) + "%&nbsp;&nbsp;" + fmtMoney(s.pnl) + "</span>";
      }
      if (ev.buys.length) {
        var b = ev.buys[0];
        var moreBuys = ev.buys.length > 1 ? " +" + (ev.buys.length - 1) + " more" : "";
        boughtHtml =
          '<span class="qc-ro-ev" style="color:var(--buy-color);">&#9650; Bought ' + roEsc(b.symbol) + moreBuys + "</span>" +
          '<span class="qc-ro-reason">' + readoutStyleReason(b.reason) + "</span>" +
          '<span class="qc-ro-shares">' + fmtShares(b.shares) + " shares @ " + fmtCur(b.price) + "</span>";
      }
      // Sold always takes the first event line when present; Bought gets
      // its OWN new line only when there's ALSO a same-day sold leg (a
      // rotation) -- a bought-only day (no sell) shows on the first event
      // line instead, so a lone Buy never leaves a blank line above it.
      line2 = soldHtml || boughtHtml;
      line3 = (soldHtml && boughtHtml) ? boughtHtml : blank;
    } else if (data.holdings && data.holdings.length) {
      var h = data.holdings[0];
      var moreH = data.holdings.length > 1 ? " +" + (data.holdings.length - 1) + " more" : "";
      var hColor = h.unrealizedPercent >= 0 ? "var(--status-good)" : "var(--status-critical)";
      line2 =
        '<span class="qc-ro-ev" style="color:var(--ink-muted);">&#9679; Holding ' + roEsc(h.symbol) + moreH + "</span>" +
        '<span class="qc-ro-result" style="color:' + hColor + '">' +
        (h.unrealizedPercent >= 0 ? "+" : "") + h.unrealizedPercent.toFixed(1) + "%&nbsp;&nbsp;" + fmtMoney(h.unrealizedDollar) + "</span>";
      line3 = blank;
    } else {
      line2 = '<span class="qc-ro-empty">No position</span>';
      line3 = blank;
    }
    el.innerHTML = '<div class="qc-ro-line">' + dateAndSeriesHtml + '</div><div class="qc-ro-line">' + line2 +
      '</div><div class="qc-ro-line">' + line3 + "</div>";
  }

  // Equity's Candles view: unlike readoutOhlcTrace (Price's own candlestick
  // toggle, always exactly one trace, read regardless of visibility -- see
  // its own comment), Equity has FOUR candlestick traces (Day/Week/Month/
  // Year, see _add_equity_candles) and only ever wants whichever one the
  // period selector currently has visible.
  function readoutActiveCandleTrace(gd) {
    for (var i = 0; i < gd.data.length; i++) {
      if (gd.data[i].type === "candlestick" && gd.data[i].visible !== false) return gd.data[i];
    }
    return null;
  }

  // Reads the active candle's own customdata (see _equity_period_candles)
  // directly -- same "don't scrape hovertext markup, read the raw fields"
  // split every other readout path on this page already uses, and this
  // trace has no hovertext at all (hoverinfo="none", nothing for the
  // floating bubble to show here).
  function computeCandlesReadout(gd, idx) {
    var trace = readoutActiveCandleTrace(gd);
    if (!trace) return null;
    var xsMs = xMsCache(trace);
    if (idx < 0 || idx >= xsMs.length) return null;
    var summary = trace.customdata && trace.customdata[idx];
    // The candle's own close IS the period-end equity total -- read
    // straight from ohlcCache rather than duplicating it into
    // _equity_period_candles' customdata as a second copy of the same
    // number.
    var equityTotal = ohlcCache(trace).close[idx];
    return { dateMs: xsMs[idx], equityTotal: equityTotal, summary: summary || null };
  }

  function renderCandlesReadout(el, data) {
    if (!data) { el.innerHTML = ""; return; }
    var s = data.summary;
    if (!s) {
      el.innerHTML = '<div class="qc-ro-line"><span class="qc-ro-date">' + fmtReadoutDate(data.dateMs) +
        '</span></div><div class="qc-ro-line"><span class="qc-ro-empty">No data</span></div>';
      return;
    }
    var retColor = s.returnPercent >= 0 ? "var(--status-good)" : "var(--status-critical)";
    // Line 1: where you stood (equity total) and how the period went
    // (return %/$) -- the two headline facts.
    var line1 =
      '<span class="qc-ro-date">' + fmtReadoutDate(data.dateMs) + "</span>" +
      '<span class="qc-ro-ind"><b>' + fmtCur(data.equityTotal) + "</b></span>" +
      '<span class="qc-ro-result" style="color:' + retColor + '">' +
      (s.returnPercent >= 0 ? "+" : "") + s.returnPercent.toFixed(1) + "%&nbsp;&nbsp;" + fmtMoney(s.returnDollar) + "</span>";

    // Line 2: context -- vs. the market, and how much trading happened.
    var line2Parts = [];
    if (s.benchmarkPercent !== null && s.benchmarkPercent !== undefined) {
      line2Parts.push('<span class="qc-ro-ind">vs S&amp;P <b>' + (s.benchmarkPercent >= 0 ? "+" : "") +
        s.benchmarkPercent.toFixed(1) + "%</b></span>");
    }
    if (s.tradeCount > 0) {
      var winRate = Math.round(s.wins / s.tradeCount * 100);
      line2Parts.push('<span class="qc-ro-shares">' + s.tradeCount + (s.tradeCount === 1 ? " trade" : " trades") +
        " &middot; " + s.wins + "W " + s.losses + "L (" + winRate + "%)</span>");
    } else {
      line2Parts.push('<span class="qc-ro-empty">No trades closed this period</span>');
    }
    var line2 = line2Parts.join("");

    // Line 3: what drove it -- the single best and worst trade, clearly
    // labeled (not just the bare symbol) since "Best TQQQ +18%" alone read
    // as ambiguous.
    var line3;
    if (s.best || s.worst) {
      var line3Parts = [];
      if (s.best) {
        line3Parts.push('<span class="qc-ro-ev" style="color:var(--status-good);">Best Trade ' + roEsc(s.best.symbol) +
          " " + (s.best.returnPercent >= 0 ? "+" : "") + s.best.returnPercent.toFixed(1) + "%</span>");
      }
      if (s.worst) {
        line3Parts.push('<span class="qc-ro-ev" style="color:var(--status-critical);">Worst Trade ' + roEsc(s.worst.symbol) +
          " " + s.worst.returnPercent.toFixed(1) + "%</span>");
      }
      line3 = line3Parts.join("");
    } else {
      line3 = '<span class="qc-ro-empty">&nbsp;</span>';
    }
    el.innerHTML = '<div class="qc-ro-line">' + line1 + '</div><div class="qc-ro-line">' + line2 +
      '</div><div class="qc-ro-line">' + line3 + "</div>";
  }

  function readoutReferenceTrace(entry) {
    if (entry.readoutKind === "price") return readoutOhlcTrace(entry.gd);
    if (entry.readoutKind === "candles-summary") return readoutActiveCandleTrace(entry.gd);
    var lines = readoutLineTraces(entry.gd);
    return lines.length ? lines[0] : null;
  }

  function renderReadoutAt(entry, idx) {
    if (!entry.readoutEl) return;
    entry.lastReadoutIdx = idx;
    if (entry.readoutKind === "price") {
      renderPriceReadout(entry.readoutEl, computePriceReadout(entry.gd, idx));
    } else if (entry.readoutKind === "candles-summary") {
      renderCandlesReadout(entry.readoutEl, computeCandlesReadout(entry.gd, idx));
    } else {
      renderLinesReadout(entry.readoutEl, computeLinesReadout(
        entry.gd, idx, entry.readoutKind === "lines-event" && equityActionsEnabled()
      ));
    }
  }

  // Updates on plain hover, independent of showInfo/press/zoom-gating above
  // (that gating exists because the FLOATING bubble is disruptive to keep on
  // screen at all times -- this fixed box has no such downside, so it can
  // just always reflect whatever's under the cursor).
  function renderReadout(entry, clientX) {
    if (!entry.readoutEl) return;
    var ref = readoutReferenceTrace(entry);
    if (!ref) return;
    var idx = readoutIdxFromClientX(entry.gd, clientX, xMsCache(ref));
    if (idx < 0) return;
    renderReadoutAt(entry, idx);
  }

  // Rest state (page load, or the cursor having left this specific chart) --
  // the most recent bar, not empty, so the box always has something real to
  // show rather than a blank space above the chart.
  function renderReadoutDefault(entry) {
    if (!entry.readoutEl) return;
    var ref = readoutReferenceTrace(entry);
    if (!ref) return;
    renderReadoutAt(entry, xMsCache(ref).length - 1);
  }

  // All charts share one tooltip/crosshair pair, so exactly one coordinator
  // decides which chart (if any) owns them on a given mousemove -- letting
  // each chart's own listener independently show/hide the shared elements
  // caused whichever chart's listener ran last to always win, hiding the
  // tooltip for every chart but the last one on the page. (charts itself is
  // declared up near THEME_KEY now -- see the comment there for why.)

  function hideOverlays() {
    tooltip.style.display = "none";
    crosshair.style.display = "none";
    crosshairH.style.display = "none";
    axisBadgeX.style.display = "none";
    axisBadgeY.style.display = "none";
    milestoneVLine.style.display = "none";
    stopLine.style.display = "none";
    axisBadgeStop.style.display = "none";
    entryLine.style.display = "none";
    axisBadgeEntry.style.display = "none";
    hideTradeLink();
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
    // Full "+" crosshair: both lines span the whole chart card (axis-label
    // margins included), same as the vertical line always has -- faint at
    // rest, opaque once showInfo (pressed, or hover-while-zoomed on Price).
    crosshair.style.left = clientX + "px";
    crosshair.style.top = rect.top + "px";
    crosshair.style.height = rect.height + "px";
    crosshair.style.borderLeftColor = showInfo ? SPIKE_PRESSED : SPIKE_FAINT;
    crosshair.style.display = "block";
    crosshairH.style.top = clientY + "px";
    crosshairH.style.left = rect.left + "px";
    crosshairH.style.width = rect.width + "px";
    crosshairH.style.borderTopColor = showInfo ? SPIKE_PRESSED : SPIKE_FAINT;
    crosshairH.style.display = "block";

    if (!showInfo) {
      tooltip.style.display = "none";
      axisBadgeX.style.display = "none";
      axisBadgeY.style.display = "none";
      milestoneVLine.style.display = "none";
      stopLine.style.display = "none";
      axisBadgeStop.style.display = "none";
      entryLine.style.display = "none";
      axisBadgeEntry.style.display = "none";
      hideTradeLink();
      return;
    }

    var fullLayout = entry.gd._fullLayout;
    var result = computeRows(entry.gd, clientX);

    // X/Y axis value badges -- shown whenever showInfo is true regardless of
    // whether any trace has data under the cursor, unlike the tooltip below
    // (which needs actual row data to be worth showing). The X badge uses
    // result.dateMs (the same nearest-BAR date the tooltip's own header
    // shows), not a raw cursor-to-date conversion -- using the raw pixel
    // position here previously showed a date up to a full bar off from the
    // tooltip's own header whenever the cursor sat left of a bar's exact
    // center, which nearestIndex() still snaps to that bar. The Y badge
    // stays a continuous, unsnapped value on purpose -- it's meant to read
    // off the exact pixel height under the cursor, not off any one trace's
    // value.
    if (result.dateMs !== null) {
      axisBadgeX.textContent = fmtAxisDate(result.dateMs);
      axisBadgeX.style.left = clientX + "px";
      // Clears Plotly's own tick-label rows below the plot -- a zoomed-in
      // date axis can draw TWO rows there (e.g. "Mar 26" plus a "2023" year
      // row underneath it), and a too-small gap here sat right on top of
      // that second row.
      axisBadgeX.style.top = (rect.top + fullLayout._size.t + fullLayout._size.h + 22) + "px";
      axisBadgeX.style.transform = "translate(-50%, 0)";
      axisBadgeX.style.display = "block";
    } else {
      axisBadgeX.style.display = "none";
    }
    // Picks row 1 (price) or row 2 (an oscillator, e.g. RSI) by where the
    // cursor actually sits -- axisForClientY is a no-op returning fl.yaxis on
    // every chart without a row 2 (unchanged from before subplots existed).
    // Each axis's own _offset (not fl._size.t) is what p2d's return value is
    // relative to -- for row 1 (or any single-row chart) that's always
    // exactly fl._size.t anyway (confirmed empirically), but row 2 sits
    // further down by its own additional offset, which _size.t alone doesn't
    // account for.
    var yAxisHere = axisForClientY(fullLayout, clientY, rect.top + fullLayout._size.t);
    var plotPxY = clientY - rect.top - yAxisHere._offset;
    var yValue = yAxisHere.p2d(plotPxY);
    axisBadgeY.textContent = fmtAxisValue(yValue, yAxisHere);
    axisBadgeY.style.left = (rect.left + fullLayout._size.l) + "px";
    axisBadgeY.style.top = clientY + "px";
    axisBadgeY.style.transform = "translate(-100%, -50%)";
    axisBadgeY.style.display = "block";

    // Deliberately ahead of the bubble's own early-return below: the
    // connector is its own affordance and stays available to someone who has
    // switched the floating bubble off in settings. Press-gated (not
    // showInfo) like the stop/entry lines -- the Price chart can satisfy
    // showInfo from plain hover once zoomed in, and a connector appearing
    // under every passing cursor is not what press-and-hold means.
    if (entry.pressed && result.tradeLink) {
      showTradeLink(entry, result.tradeLink, rect, clientX, clientY);
    } else {
      hideTradeLink();
    }

    if (!result.rows.length || !bubbleEnabled()) {
      tooltip.style.display = "none";
      milestoneVLine.style.display = "none";
      stopLine.style.display = "none";
      axisBadgeStop.style.display = "none";
      entryLine.style.display = "none";
      axisBadgeEntry.style.display = "none";
      return;
    }
    tooltip.innerHTML = buildRows(result);

    // Press-and-hold on (or near) a "Milestone" marker OR a "Buy" marker whose
    // trade has a fixed stop-loss: pin a vertical guide to that exact bar
    // and a horizontal soft-red line at the stop price, plus a red Y-axis
    // badge with the actual stop price (same treatment as the black
    // current-price badge), so it's visually obvious both WHERE and AT WHAT
    // PRICE the stop sat. Gated on entry.pressed specifically (not just
    // showInfo, which the Price chart can also satisfy from plain hover
    // once zoomed in) -- this is a press-and-hold-only affordance.
    if (entry.pressed && result.stopInfo) {
      var fl = entry.gd._fullLayout;
      var xPx = fl.xaxis.d2p(new Date(result.stopInfo.dateMs));
      var yPx = fl.yaxis.d2p(result.stopInfo.stopLevel);
      milestoneVLine.style.left = (rect.left + fl._size.l + xPx) + "px";
      milestoneVLine.style.top = (rect.top + fl._size.t) + "px";
      milestoneVLine.style.height = fl._size.h + "px";
      milestoneVLine.style.display = "block";
      stopLine.style.left = (rect.left + fl._size.l) + "px";
      stopLine.style.width = fl._size.w + "px";
      stopLine.style.top = (rect.top + fl._size.t + yPx) + "px";
      stopLine.style.display = "block";
      axisBadgeStop.textContent = fmtAxisValue(result.stopInfo.stopLevel, fl.yaxis);
      axisBadgeStop.style.left = (rect.left + fl._size.l) + "px";
      axisBadgeStop.style.top = (rect.top + fl._size.t + yPx) + "px";
      axisBadgeStop.style.transform = "translate(-100%, -50%)";
      axisBadgeStop.style.display = "block";
      // Same idea, at the trade's actual entry (buy) price -- a distinct
      // dotted/neutral line (see .qc-entryline), never confusable with the
      // dashed red stop line it sits alongside. Only drawn when a matching
      // trade was actually found (see computeRows) -- e.g. never for a
      // still-hypothetical bar with no trade covering it.
      if (result.stopInfo.entryPrice !== null && result.stopInfo.entryPrice !== undefined) {
        var entryYPx = fl.yaxis.d2p(result.stopInfo.entryPrice);
        entryLine.style.left = (rect.left + fl._size.l) + "px";
        entryLine.style.width = fl._size.w + "px";
        entryLine.style.top = (rect.top + fl._size.t + entryYPx) + "px";
        entryLine.style.display = "block";
        axisBadgeEntry.textContent = fmtAxisValue(result.stopInfo.entryPrice, fl.yaxis);
        axisBadgeEntry.style.left = (rect.left + fl._size.l) + "px";
        axisBadgeEntry.style.top = (rect.top + fl._size.t + entryYPx) + "px";
        axisBadgeEntry.style.transform = "translate(-100%, -50%)";
        axisBadgeEntry.style.display = "block";
      } else {
        entryLine.style.display = "none";
        axisBadgeEntry.style.display = "none";
      }
    } else {
      milestoneVLine.style.display = "none";
      stopLine.style.display = "none";
      axisBadgeStop.style.display = "none";
      entryLine.style.display = "none";
      axisBadgeEntry.style.display = "none";
    }
    // position:fixed wants viewport-relative coordinates (clientX/Y), not
    // page-relative (pageX/Y) -- using pageX/Y here previously meant the
    // tooltip landed further and further off from the cursor the more the
    // page was scrolled before the interaction even started.
    //
    // Default placement is right and above the cursor, but that can run the
    // tooltip off any edge of the viewport depending on where the cursor is
    // (e.g. bottom-right corner of the screen) -- so it's measured off-screen
    // first, then flipped to whichever side of the cursor actually has room,
    // and clamped as a last resort so it's never partly unreadable.
    tooltip.style.left = "-9999px";
    tooltip.style.top = "0px";
    tooltip.style.display = "block";
    var tw = tooltip.offsetWidth, th = tooltip.offsetHeight;
    var vw = window.innerWidth, vh = window.innerHeight;
    var left = clientX + 16;
    if (left + tw > vw - 4) left = clientX - tw - 16;
    if (left < 4) left = 4;
    var top = clientY - th - 12;
    if (top < 4) top = clientY + 16;
    if (top + th > vh - 4) top = vh - th - 4;
    tooltip.style.left = left + "px";
    tooltip.style.top = top + "px";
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
    if (clientX < plotLeft) {
      // Restricted to row 1's (price) own band, not the whole plot height --
      // a no-op restriction on any chart without a row 2 (band == the whole
      // plot area there, same as before subplots existed). Dragging next to
      // a row-2 oscillator (e.g. RSI) does nothing: its range is always
      // fixed [0, 100], nothing to manually zoom.
      var band = axisBandPx(fl, "yaxis", plotTop);
      if (clientY >= band[0] && clientY <= band[1]) return "y";
      return null;
    }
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
  function computeYRangeForXRange(gd, lo, hi) {
    var minY = Infinity, maxY = -Infinity;
    gd.data.forEach(function (trace) {
      // A row-2 oscillator (e.g. RSI, see _price_figure) has its own fixed
      // [0, 100] range, permanently -- never folded into row 1's (price)
      // auto-fit scan, which this Y-fit-to-visible-X is exclusively for.
      if (trace.yaxis === "y2") return;
      if (trace.mode && trace.mode.indexOf("markers") !== -1 || !trace.x || !trace.x.length) return;
      var xsMs = xMsCache(trace);
      // A candlestick trace (Price's own, or Equity's monthly one -- see
      // _add_equity_candles) has no .y at all (open/high/low/close
      // instead), so it needs its own read here -- high/low are its real
      // vertical extent, unlike yCache(trace) on a trace like this, which
      // silently decodes to an empty array (no .y to decode) and would
      // otherwise make this scan just skip it entirely, potentially
      // clipping candles out of the fitted range once zoomed in.
      if (trace.type === "candlestick") {
        var ohlc = ohlcCache(trace);
        for (var k = 0; k < xsMs.length; k++) {
          if (xsMs[k] < lo || xsMs[k] > hi) continue;
          var h = ohlc.high[k], l = ohlc.low[k];
          if (h !== null && h !== undefined && !isNaN(h) && h > maxY) maxY = h;
          if (l !== null && l !== undefined && !isNaN(l) && l < minY) minY = l;
        }
        return;
      }
      var ys = yCache(trace);
      for (var i = 0; i < xsMs.length; i++) {
        if (xsMs[i] < lo || xsMs[i] > hi) continue;
        var y = ys[i];
        if (y === null || y === undefined || isNaN(y)) continue;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    });
    if (!isFinite(minY) || !isFinite(maxY)) return null;
    var pad = (maxY - minY) * 0.08 || Math.abs(maxY) * 0.05 || 1;
    return [minY - pad, maxY + pad];
  }

  function fitYToVisibleX(gd) {
    var xa = gd._fullLayout.xaxis;
    var lo = toMs(xa.range[0]), hi = toMs(xa.range[1]);
    var yRange = computeYRangeForXRange(gd, lo, hi);
    if (!yRange) return;
    Plotly.relayout(gd, { "yaxis.range": yRange });
  }

  function attach(gd) {
    if (!gd || gd.__qcInteractionAttached) return;
    gd.__qcInteractionAttached = true;
    var card = gd.closest(".qc-chart-card");
    var mode = (card && card.getAttribute("data-qc-mode")) || "press";
    var range = gd._fullLayout.xaxis.range;
    var readoutEl = card && card.querySelector(".qc-readout");
    var entry = {
      gd: gd, pressed: false, mode: mode, fullRangeMs: [toMs(range[0]), toMs(range[1])],
      axisDrag: null, lastXRangeMs: [toMs(range[0]), toMs(range[1])], updatingY: false,
      readoutEl: readoutEl, readoutKind: readoutEl ? readoutEl.getAttribute("data-qc-readout-kind") : null,
      lastReadoutIdx: null,
    };
    charts.push(entry);
    if (readoutEl) {
      sizeReadoutNumWidths(entry);
      renderReadoutDefault(entry);
      // Own listener, not the shared window-level pointermove below --
      // the box has no "which chart owns the cursor right now" ambiguity
      // the floating bubble does (each card has its own, always-visible
      // box), and reverting to the last bar on leave (not hiding) matches
      // its whole point: something real is always showing above the chart.
      gd.addEventListener("pointerleave", function () { renderReadoutDefault(entry); });
    }

    // Pointer Events (not mousedown/mouseup) -- Safari in particular can
    // otherwise start its own native text/element-selection drag on
    // press-and-move over chart SVG content, which swallows the press before
    // our own state ever updates; user-select:none (see .qc-chart-card CSS)
    // handles that here instead of preventDefault(), because canceling
    // pointerdown suppresses the browser's compatibility mousedown event per
    // spec -- and Plotly's own dragmode="pan" (Price chart only) is built on
    // that legacy mousedown, so calling preventDefault() here broke panning.
    gd.addEventListener("pointerdown", function (e) {
      // Axis-margin drag-to-zoom only kicks in once already zoomed in -- at
      // the default 100% view there's nothing meaningful to zoom out to, so
      // it's not offered there (same rule that gates the plain-hover info).
      if (entry.mode === "hover" && isZoomed(entry)) {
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
      // Unconditionally, ahead of the render below: releasing OUTSIDE the
      // chart (pressed on a marker, dragged off, let go) never reaches that
      // render at all, which would leave a press-and-hold-only connector
      // drawn with nothing being held. The other overlays tolerate that --
      // the next pointermove hides them via hideOverlays -- but a line
      // pinned across the plot is far more conspicuous while it lasts.
      hideTradeLink();
      if (entryAt(e.clientX, e.clientY) === entry) render(entry, e.clientX, e.clientY);
    });

    if (mode === "hover") {
      // dragmode starts at false (see _price_figure) -- at the fully-zoomed-
      // out default view there's nothing to pan into, and leaving Plotly's
      // native pan armed there was swallowing the press-and-hold tooltip
      // gesture (its own mousedown handling took over the press even though
      // the drag itself moved nothing). So pan is only armed once actually
      // zoomed in, and disarmed again the moment a reset/zoom-out brings the
      // view back to the full range -- toggled here on every relayout since
      // that covers every way the range can change (buttons, axis-margin
      // drag, double-click, native pan itself).
      entry.panEnabled = false;
      gd.on("plotly_relayout", function () {
        var zoomed = isZoomed(entry);
        if (zoomed !== entry.panEnabled) {
          entry.panEnabled = zoomed;
          Plotly.relayout(gd, { dragmode: zoomed ? "pan" : false });
        }
        if (entry.updatingY) return;
        var xa = gd._fullLayout.xaxis;
        var curXMs = [toMs(xa.range[0]), toMs(xa.range[1])];
        if (curXMs[0] === entry.lastXRangeMs[0] && curXMs[1] === entry.lastXRangeMs[1]) return;
        entry.lastXRangeMs = curXMs;
        entry.updatingY = true;
        fitYToVisibleX(gd);
        setTimeout(function () { entry.updatingY = false; }, 0);
      });

      // Zooms in centered on a clicked point: a plain Plotly.relayout jump
      // (no Plotly.animate -- the eased version felt laggy in practice).
      // Also sets entry.updatingY/lastXRangeMs itself before calling
      // relayout, since it already computes the correct Y range together
      // with X in the same call -- without that, the plotly_relayout
      // listener above sees X change and redundantly recomputes and
      // re-relayouts Y a second time right after, which is most of what made
      // this feel slow.
      function zoomInAt(clientX, clientY, factor) {
        var xa = gd._fullLayout.xaxis;
        var rect = gd.getBoundingClientRect();
        var plotPx = clientX - rect.left - gd._fullLayout._size.l;
        var clickedMs = toMs(xa.p2d(plotPx));
        var range = xa.range;
        var lo = toMs(range[0]), hi = toMs(range[1]);
        var newHalfWidth = (hi - lo) * factor / 2;
        var newLo = clickedMs - newHalfWidth, newHi = clickedMs + newHalfWidth;
        var layoutUpdate = {
          "xaxis.range": [new Date(newLo).toISOString(), new Date(newHi).toISOString()],
        };
        var yRange = computeYRangeForXRange(gd, newLo, newHi);
        if (yRange) layoutUpdate["yaxis.range"] = yRange;
        entry.updatingY = true;
        entry.lastXRangeMs = [newLo, newHi];
        Plotly.relayout(gd, layoutUpdate).then(function () { entry.updatingY = false; });
      }

      // Double-click always zooms to exactly 1/5 of the current visible
      // width, same flat 5x factor as right-click every time (no "first
      // click is different" case) -- the only difference between the two
      // gestures is needing two clicks instead of one.
      //
      // Detected from plain "click" events, not "dblclick" -- Plotly's own
      // click handling (confirmed empirically) never lets a native dblclick
      // reach this listener at all, even with config.doubleClick: false, so
      // two clicks close together in both time and position are treated as
      // one instead.
      var lastClickTime = 0, lastClickX = 0, lastClickY = 0;
      gd.addEventListener("click", function (e) {
        var isDouble = e.timeStamp - lastClickTime < 400 &&
          Math.abs(e.clientX - lastClickX) < 8 && Math.abs(e.clientY - lastClickY) < 8;
        lastClickTime = e.timeStamp;
        lastClickX = e.clientX;
        lastClickY = e.clientY;
        if (!isDouble || axisZone(gd, e.clientX, e.clientY)) return;
        lastClickTime = 0;
        zoomInAt(e.clientX, e.clientY, 0.2);
      });

      // Right-click always zooms to exactly 1/5 of the current visible
      // width in one jump, centered on the clicked point -- a fast way to
      // jump way into a spot without repeated double-clicking. Always the
      // same 5x factor, every time, regardless of whether this is the first
      // zoom from the default view or the hundredth -- unlike double-click's
      // 50%-then-20% progression, there's no "first time is different" case
      // here. The browser's own context menu is suppressed here since
      // right-click is repurposed as this gesture; it's left alone over the
      // axis-margin zones so those keep their normal drag-to-zoom behavior
      // undisturbed.
      gd.addEventListener("contextmenu", function (e) {
        if (axisZone(gd, e.clientX, e.clientY)) return;
        e.preventDefault();
        zoomInAt(e.clientX, e.clientY, 0.2);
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
    renderReadout(entry, e.clientX);
    if (entry.mode === "hover" && isZoomed(entry)) {
      var zone = axisZone(entry.gd, e.clientX, e.clientY);
      if (zone) {
        entry.gd.style.cursor = zone === "y" ? "ns-resize" : "ew-resize";
        hideOverlays();
        return;
      }
    }
    // Main plot area cursor is handled by the .nsewdrag.drag CSS rule above
    // (Plotly derives its own cursor there from axis fixedrange, not
    // dragmode, so it can't be corrected via inline style on this outer div
    // at all -- see that rule's comment). Just clear any leftover
    // axis-zone cursor here.
    if (entry.mode === "hover") entry.gd.style.cursor = "";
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

  // ---------------------------------------------------------------------
  // Jump to a date / month / year.
  //
  // The same picker markup (see _DATE_JUMP_POPOVER_HTML) is mounted twice,
  // differing only in what it moves -- held per popover on root.__qcJump:
  //   - the page-level control docked over the settings gear moves EVERY
  //     chart, keeping them aligned with each other, and reveals its own
  //     Reset once it has;
  //   - a card header's own control moves ONLY that card's chart, which is
  //     the "look at this one chart's period" case; that card's existing
  //     Reset button already undoes it.
  // Bounds are per-target too: the global picker offers the union of every
  // chart's dates, a header picker only its own chart's, which on a
  // multi-symbol report is often the shorter series.
  //
  // Price and Equity refit their own Y on the way (their plotly_relayout
  // handler already calls fitYToVisibleX); Drawdown deliberately does not --
  // its curve is filled down to zero, and refitting Y to just the visible
  // window would crop that baseline out of view.
  //
  // All the date math below is in UTC (Date.UTC, getUTCFullYear, ...) rather
  // than local time, for the same reason fmtDate/fmtAxisDate read their parts
  // with getUTC* -- that is the frame a bar's timestamp lands in. Plotly
  // serializes x as a bare "2023-03-14T00:00:00.000000" with no zone, whose
  // six fractional digits put it outside the spec's Date Time String Format,
  // so each engine falls back to its own parser: V8 lands on UTC (confirmed
  // empirically -- the crosshair's date badge reads the correct day west and
  // east of Greenwich alike), JavaScriptCore on local. Following the UTC
  // reading keeps a month boundary computed here in the same frame as the
  // bounds it is clamped against, and as the dates every other function on
  // this page prints. Handing the result back as an ISO string is the same
  // round trip zoomAction already does.
  var MONTH_FULL = ["January", "February", "March", "April", "May", "June", "July",
                    "August", "September", "October", "November", "December"];
  var DAY_MS = 86400000;
  var globalReset = document.getElementById("qc-global-reset");

  // Full data extent of one chart -- every visible non-marker trace, not just
  // the first: a benchmark line can start earlier than the strategy's own.
  function chartBoundsMs(gd) {
    var lo = Infinity, hi = -Infinity;
    (gd.data || []).forEach(function (trace) {
      if (trace.visible === false || !trace.x || !trace.x.length) return;
      if (trace.mode && trace.mode.indexOf("markers") !== -1) return;
      var xs = xMsCache(trace);
      if (!xs.length) return;
      if (xs[0] < lo) lo = xs[0];
      if (xs[xs.length - 1] > hi) hi = xs[xs.length - 1];
    });
    return (isFinite(lo) && isFinite(hi)) ? [lo, hi] : null;
  }

  function unionBoundsMs(entries) {
    var lo = Infinity, hi = -Infinity;
    for (var i = 0; i < entries.length; i++) {
      var b = chartBoundsMs(entries[i].gd);
      if (!b) continue;
      if (b[0] < lo) lo = b[0];
      if (b[1] > hi) hi = b[1];
    }
    return (isFinite(lo) && isFinite(hi)) ? [lo, hi] : null;
  }

  // Which charts a given picker drives, resolved once at wiring time.
  function jumpTargetFor(root) {
    if (root.classList.contains("qc-datejump--global")) {
      return { entries: charts, bounds: unionBoundsMs(charts), isGlobal: true };
    }
    var card = root.closest(".qc-chart-card");
    var gd = card && card.querySelector(".plotly-graph-div");
    var own = null;
    for (var i = 0; i < charts.length; i++) if (charts[i].gd === gd) own = charts[i];
    if (!own) return null;
    return { entries: [own], bounds: chartBoundsMs(gd), isGlobal: false };
  }

  function showGlobalReset(visible) {
    if (globalReset) globalReset.classList.toggle("qc-global-reset--visible", visible);
  }

  function applyJumpRange(root, loMs, hiMs) {
    var target = root.__qcJump;
    // Clamped to where data actually exists -- picking the first or last year
    // of a backtest that starts in June or ends in April would otherwise open
    // with half the chart as empty margin.
    if (loMs < target.bounds[0]) loMs = target.bounds[0];
    if (hiMs > target.bounds[1]) hiMs = target.bounds[1];
    if (hiMs - loMs < DAY_MS) hiMs = loMs + DAY_MS;
    var range = [new Date(loMs).toISOString(), new Date(hiMs).toISOString()];
    target.entries.forEach(function (entry) { Plotly.relayout(entry.gd, { "xaxis.range": range }); });
    if (target.isGlobal) showGlobalReset(true);
  }

  // "Max", and the global Reset button -- handed back to Plotly's own
  // autorange rather than to the stored bounds, so it lands on exactly the
  // same view as a card's own Reset button.
  function resetCharts(entries) {
    entries.forEach(function (entry) {
      Plotly.relayout(entry.gd, { "xaxis.autorange": true, "yaxis.autorange": true });
    });
  }

  function fillSelect(sel, options, keepValue) {
    var previous = keepValue ? sel.value : null;
    sel.innerHTML = "";
    options.forEach(function (opt) {
      var el = document.createElement("option");
      el.value = opt[0];
      el.textContent = opt[1];
      sel.appendChild(el);
    });
    if (previous !== null) sel.value = previous;
    // Re-selecting a value the new list doesn't have leaves selectedIndex at
    // -1 (e.g. December still picked when switching to a year whose data ends
    // in April) -- fall back to the first real option rather than a blank box.
    if (sel.selectedIndex < 0) sel.selectedIndex = 0;
  }

  // Months/days are rebuilt per selection rather than listed statically,
  // because an edge year only partly exists: a backtest starting 2019-06-03
  // offers June..December for 2019 and all twelve for every year after.
  function fillJumpMonths(root) {
    var bounds = root.__qcJump.bounds;
    var year = Number(root.querySelector(".qc-datejump-year").value);
    var options = [["all", "All months"]];
    for (var m = 0; m < 12; m++) {
      var start = Date.UTC(year, m, 1);
      var end = Date.UTC(year, m + 1, 1) - 1;
      if (end < bounds[0] || start > bounds[1]) continue;
      options.push([String(m), MONTH_FULL[m]]);
    }
    fillSelect(root.querySelector(".qc-datejump-month"), options, true);
  }

  function fillJumpDays(root) {
    var bounds = root.__qcJump.bounds;
    var year = Number(root.querySelector(".qc-datejump-year").value);
    var month = root.querySelector(".qc-datejump-month").value;
    var daySel = root.querySelector(".qc-datejump-day");
    // A whole year has no meaningful single day to offer -- the Day select
    // stays present (so the popover's height never jumps) but inert.
    if (month === "all") {
      fillSelect(daySel, [["all", "All days"]], false);
      daySel.disabled = true;
      return;
    }
    daySel.disabled = false;
    var m = Number(month);
    var options = [["all", "All days"]];
    var daysInMonth = new Date(Date.UTC(year, m + 1, 0)).getUTCDate();
    for (var d = 1; d <= daysInMonth; d++) {
      var start = Date.UTC(year, m, d);
      var end = start + DAY_MS - 1;
      if (end < bounds[0] || start > bounds[1]) continue;
      options.push([String(d), String(d)]);
    }
    fillSelect(daySel, options, true);
  }

  function jumpFromSelects(root) {
    var year = Number(root.querySelector(".qc-datejump-year").value);
    var month = root.querySelector(".qc-datejump-month").value;
    var day = root.querySelector(".qc-datejump-day").value;
    if (month === "all") {
      applyJumpRange(root, Date.UTC(year, 0, 1), Date.UTC(year + 1, 0, 1) - 1);
      return;
    }
    var m = Number(month);
    if (day === "all") {
      applyJumpRange(root, Date.UTC(year, m, 1), Date.UTC(year, m + 1, 1) - 1);
      return;
    }
    // A single day is a point, not a period: shown with a month of context on
    // either side, so the bar can be read against what led into it. Date.UTC's
    // own month rollover handles January/December (month -1 / +12) correctly.
    var d = Number(day);
    applyJumpRange(root, Date.UTC(year, m - 1, d), Date.UTC(year, m + 1, d));
  }

  // Presets are anchored to the last date with data, not to today -- a backtest
  // that ended two years ago would otherwise have every one of them land on
  // empty space past the end of the series.
  function jumpPreset(root, name) {
    var target = root.__qcJump;
    if (name === "max") {
      resetCharts(target.entries);
      // Back at the full range, so there is nothing left for the global
      // Reset to undo.
      if (target.isGlobal) showGlobalReset(false);
      return;
    }
    var end = new Date(target.bounds[1]);
    var lo = (name === "ytd")
      ? Date.UTC(end.getUTCFullYear(), 0, 1)
      : Date.UTC(end.getUTCFullYear() - Number(name), end.getUTCMonth(), end.getUTCDate());
    applyJumpRange(root, lo, target.bounds[1]);
  }

  function closeDateJumps() {
    document.querySelectorAll(".qc-datejump--open").forEach(function (el) {
      el.classList.remove("qc-datejump--open");
    });
  }

  document.querySelectorAll(".qc-datejump").forEach(function (root) {
    var target = jumpTargetFor(root);
    // No dated traces to jump within (or, for a header control, no chart of
    // its own) -- drop the control rather than leave a button that opens an
    // empty picker.
    if (!target || !target.bounds) {
      root.style.display = "none";
      return;
    }
    root.__qcJump = target;
    var yearSel = root.querySelector(".qc-datejump-year");
    var monthSel = root.querySelector(".qc-datejump-month");
    var years = [];
    // Newest first: the end of a backtest is the more common place to want to
    // look, and it puts the default selection at the top of the list.
    for (var y = new Date(target.bounds[1]).getUTCFullYear(); y >= new Date(target.bounds[0]).getUTCFullYear(); y--) {
      years.push([String(y), String(y)]);
    }
    fillSelect(yearSel, years, false);
    fillJumpMonths(root);
    fillJumpDays(root);

    yearSel.addEventListener("change", function () {
      fillJumpMonths(root);
      fillJumpDays(root);
    });
    monthSel.addEventListener("change", function () { fillJumpDays(root); });

    root.querySelector(".qc-datejump-btn").addEventListener("click", function (e) {
      // Stops the document-level close handler below from immediately undoing
      // this same click, and keeps the click off the card's collapse toggle.
      e.stopPropagation();
      var wasOpen = root.classList.contains("qc-datejump--open");
      closeDateJumps();
      closeSettingsPopover();
      if (!wasOpen) root.classList.add("qc-datejump--open");
    });
    // Everything inside the popover (selects included) has to be clickable
    // without the document handler treating it as a click-away.
    root.querySelector(".qc-datejump-popover").addEventListener("click", function (e) {
      e.stopPropagation();
    });
    root.querySelector(".qc-datejump-go").addEventListener("click", function () {
      jumpFromSelects(root);
      closeDateJumps();
    });
    root.querySelectorAll(".qc-datejump-preset").forEach(function (chip) {
      // Presets bypass the selects entirely, so they apply on the spot rather
      // than waiting for Go.
      chip.addEventListener("click", function () {
        jumpPreset(root, chip.getAttribute("data-preset"));
        closeDateJumps();
      });
    });
  });

  if (globalReset) {
    globalReset.addEventListener("click", function (e) {
      e.stopPropagation();
      resetCharts(charts);
      showGlobalReset(false);
      closeDateJumps();
    });
  }
  document.addEventListener("click", closeDateJumps);
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") closeDateJumps();
  });

  // Line/Candles view toggle: finds the two traces by their " price"/
  // " candles" name suffix (see _price_figure) rather than a fixed index,
  // so this doesn't silently point at the wrong trace if the figure's trace
  // order ever changes.
  document.querySelectorAll(".qc-view-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var card = btn.closest(".qc-chart-card");
      var gd = card && card.querySelector(".plotly-graph-div");
      if (!gd) return;
      var priceIdx = -1, candleIdx = -1;
      gd.data.forEach(function (trace, i) {
        if (typeof trace.name !== "string") return;
        if (trace.name.slice(-6) === " price") priceIdx = i;
        if (trace.name.slice(-8) === " candles") candleIdx = i;
      });
      if (priceIdx < 0 || candleIdx < 0) return;
      var view = btn.getAttribute("data-view");
      Plotly.restyle(gd, { visible: view === "line" }, [priceIdx]);
      Plotly.restyle(gd, { visible: view === "candles" }, [candleIdx]);
      card.querySelectorAll(".qc-view-btn").forEach(function (b) {
        b.classList.toggle("qc-view-btn--active", b === btn);
      });
    });
  });

  // Shared by both handlers below -- declared once, ahead of either, so
  // there's no dependence on hoisting order between them.
  var CANDLE_NAME_BY_PERIOD = { D: "Equity (daily)", W: "Equity (weekly)", M: "Equity (monthly)", Y: "Equity (yearly)" };

  // Equity Lines/Candles toggle. Unlike Price's Line/Candles switch (one
  // line trace, one candlestick trace, matched by a " price"/" candles"
  // name suffix), Equity's "Lines" state covers several traces at once
  // (the Strategy line, every benchmark line, the Action markers) and
  // "Candles" is whichever ONE of four period traces (see
  // _add_equity_candles) the period selector below has picked -- so this
  // classifies every trace by TYPE in one pass and restyles them all in a
  // single Plotly.restyle call, rather than several. The Action trace is
  // special-cased: switching back to Lines must respect the "Buy/sell
  // action markers" settings toggle (equityActionsEnabled()), not force it
  // back on unconditionally -- see applyEquityActionsSetting, which has
  // the matching special case for the reverse direction.
  document.querySelectorAll(".qc-equity-view-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var card = btn.closest(".qc-chart-card");
      var gd = card && card.querySelector(".plotly-graph-div");
      if (!gd || !gd.data.length) return;
      var view = btn.getAttribute("data-view");
      var isCandles = view === "candles";
      var periodToggle = card.querySelector(".qc-equity-period-toggle");
      var activePeriodBtn = periodToggle && periodToggle.querySelector(".qc-equity-period-btn--active");
      var activePeriod = activePeriodBtn ? activePeriodBtn.getAttribute("data-period") : "M";
      var targetCandleName = CANDLE_NAME_BY_PERIOD[activePeriod];
      var visibleUpdates = gd.data.map(function (trace) {
        if (trace.type === "candlestick") return isCandles && trace.name === targetCandleName;
        if (trace.name === "Action") return !isCandles && equityActionsEnabled();
        return !isCandles;
      });
      Plotly.restyle(gd, { visible: visibleUpdates });
      if (periodToggle) periodToggle.style.display = isCandles ? "flex" : "none";
      card.querySelectorAll(".qc-equity-view-btn").forEach(function (b) {
        b.classList.toggle("qc-equity-view-btn--active", b === btn);
      });
      var readoutEl = card.querySelector(".qc-readout");
      var newKind = isCandles ? "candles-summary" : "lines-event";
      if (readoutEl) readoutEl.setAttribute("data-qc-readout-kind", newKind);
      for (var i = 0; i < charts.length; i++) {
        if (charts[i].gd !== gd) continue;
        charts[i].readoutKind = newKind;
        if (charts[i].lastReadoutIdx === null) renderReadoutDefault(charts[i]);
        else renderReadoutAt(charts[i], charts[i].lastReadoutIdx);
        break;
      }
    });
  });

  // Equity's Day/Week/Month/Year period selector -- only meaningful (and
  // only visible, see the Lines/Candles handler above) once Candles is the
  // active view. Same single-restyle-call idea: exactly one of the four
  // candlestick traces (see _add_equity_candles) becomes visible, every
  // other trace's current visibility is left untouched.
  document.querySelectorAll(".qc-equity-period-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var card = btn.closest(".qc-chart-card");
      var gd = card && card.querySelector(".plotly-graph-div");
      if (!gd || !gd.data.length) return;
      var targetCandleName = CANDLE_NAME_BY_PERIOD[btn.getAttribute("data-period")];
      var sawCandlestick = false;
      var visibleUpdates = gd.data.map(function (trace) {
        if (trace.type === "candlestick") {
          sawCandlestick = true;
          return trace.name === targetCandleName;
        }
        return trace.visible !== false;
      });
      if (!sawCandlestick) return;
      Plotly.restyle(gd, { visible: visibleUpdates });
      card.querySelectorAll(".qc-equity-period-btn").forEach(function (b) {
        b.classList.toggle("qc-equity-period-btn--active", b === btn);
      });
      for (var i = 0; i < charts.length; i++) {
        if (charts[i].gd !== gd) continue;
        if (charts[i].readoutKind === "candles-summary") {
          if (charts[i].lastReadoutIdx === null) renderReadoutDefault(charts[i]);
          else renderReadoutAt(charts[i], charts[i].lastReadoutIdx);
        }
        break;
      }
    });
  });

  // Collapsible sections: one mechanism shared by every top-level card
  // (Price/Equity/Drawdown/Configuration/Statistics) AND each per-symbol
  // accordion item nested inside a multi-symbol Price section (see
  // .qc-section/-toggle/-body CSS and _section_header_html on the Python
  // side) -- toggling the ancestor .qc-section's class is all either level
  // needs, since a nested accordion item's own .qc-section-body is just as
  // much a "direct child of the section being toggled" as a top-level
  // card's chart/table content is. Plotly.Plots.resize on expand guards
  // against a chart that was sized while its container was display:none
  // (e.g. the page was resized while collapsed) -- a no-op most of the
  // time, but cheap insurance against a squashed-looking chart.
  document.querySelectorAll(".qc-section-toggle").forEach(function (toggle) {
    toggle.addEventListener("click", function () {
      var section = toggle.closest(".qc-section");
      if (!section) return;
      var stillCollapsed = section.classList.toggle("qc-section--collapsed");
      if (!stillCollapsed) {
        section.querySelectorAll(".plotly-graph-div").forEach(function (gd) {
          if (gd.offsetParent !== null) Plotly.Plots.resize(gd);
        });
      }
    });
  });

  // Orders "Show reason" toggle (see _ORDERS_REASON_TOGGLE_HTML) -- purely a
  // CSS class flip, the Reason <td>/<th> cells are always in the DOM (see
  // _orders_table_html), just display:none until this is checked.
  document.querySelectorAll(".qc-orders-reason-checkbox").forEach(function (checkbox) {
    checkbox.addEventListener("change", function () {
      var section = checkbox.closest(".qc-section");
      var wrap = section && section.querySelector(".qc-orders-wrap");
      if (wrap) wrap.classList.toggle("qc-orders-wrap--show-reason", checkbox.checked);
    });
  });

  // Orders table pager + Date sort (see _orders_table_html). Pagination is
  // recomputed from the rows' CURRENT order (not a fixed data-page baked in
  // at render time) since that order changes whenever Date's sort is
  // toggled -- must match _ORDERS_PAGE_SIZE in equity.py.
  var QC_ORDERS_PAGE_SIZE = 20;
  document.querySelectorAll(".qc-orders-wrap").forEach(function (wrap) {
    var tbody = wrap.querySelector("tbody");
    var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
    var pager = wrap.nextElementSibling;
    if (!pager || !pager.classList.contains("qc-pager")) return;
    var input = pager.querySelector(".qc-pager-input");
    var totalPagesEl = pager.querySelector(".qc-pager-total");
    var current = 1;
    var sortAscending = true; // oldest first -- matches the rows' initial order

    function totalPages() {
      return Math.max(1, Math.ceil(rows.length / QC_ORDERS_PAGE_SIZE));
    }
    function render() {
      var pages = totalPages();
      if (current < 1) current = 1;
      if (current > pages) current = pages;
      rows.forEach(function (row, i) {
        var page = Math.floor(i / QC_ORDERS_PAGE_SIZE) + 1;
        row.style.display = page === current ? "" : "none";
      });
      input.value = current;
      totalPagesEl.textContent = pages;
    }
    pager.querySelectorAll(".qc-pager-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var action = btn.getAttribute("data-page-action");
        if (action === "first") current = 1;
        else if (action === "prev") current -= 1;
        else if (action === "next") current += 1;
        else if (action === "last") current = totalPages();
        render();
      });
    });
    // Typing a page number directly -- Enter commits it (blur also commits,
    // via the change event, for anyone who clicks away instead of pressing
    // Enter); render() itself clamps out-of-range input back into bounds.
    input.addEventListener("keydown", function (e) {
      if (e.key !== "Enter") return;
      current = Math.round(Number(input.value)) || 1;
      render();
    });
    input.addEventListener("change", function () {
      current = Math.round(Number(input.value)) || 1;
      render();
    });

    // Date column sort toggle -- data-date is a plain "YYYY-MM-DD" string
    // (see _orders_table_html), which ordinary string comparison already
    // sorts correctly, no real Date parsing needed. Re-appending each row
    // in its new order is enough to reorder the actual <tr> elements
    // (appendChild on a node already in the document MOVES it rather than
    // duplicating it).
    var dateHeader = wrap.querySelector(".qc-orders-sortable");
    if (dateHeader) {
      dateHeader.addEventListener("click", function () {
        sortAscending = !sortAscending;
        rows.sort(function (a, b) {
          var da = a.getAttribute("data-date"), db = b.getAttribute("data-date");
          if (da === db) return 0;
          var cmp = da < db ? -1 : 1;
          return sortAscending ? cmp : -cmp;
        });
        rows.forEach(function (row) { tbody.appendChild(row); });
        dateHeader.querySelector(".qc-orders-sort-arrow").innerHTML = sortAscending ? "&#8593;" : "&#8595;";
        current = 1;
        render();
      });
    }

    render();
  });

  // Header config pills (e.g. "Trailing"): press-and-hold shows the same
  // explanation carried in the pill's own `title` attribute, instead of
  // relying on a real dwell-timed :hover the rest of this report never
  // uses -- consistent with the "press to reveal info" convention already
  // established for candles/markers/milestone info. Reuses the shared
  // #qc-tooltip element (it's just a plain fixed-position div, not
  // exclusively owned by the chart interaction code above).
  document.querySelectorAll(".header-config-pill--has-info").forEach(function (pill) {
    var text = pill.getAttribute("title");
    // Removed so a native browser tooltip can't also appear (on a real,
    // lingering hover) and visually fight this custom one.
    pill.removeAttribute("title");
    var showing = false;
    pill.addEventListener("pointerdown", function (e) {
      showing = true;
      tooltip.innerHTML = text;
      // The shared tooltip's CSS is nowrap (right for the chart's short,
      // single-line rows) -- this is a full sentence, so it needs to wrap
      // into a paragraph instead of rendering as one giant unbroken line.
      // Reset back to the CSS default on pointerup below, since these
      // inline styles would otherwise linger and break the chart tooltip's
      // own layout the next time it shows.
      tooltip.style.whiteSpace = "normal";
      tooltip.style.maxWidth = "280px";
      tooltip.style.left = "-9999px";
      tooltip.style.top = "0px";
      tooltip.style.display = "block";
      var tw = tooltip.offsetWidth, th = tooltip.offsetHeight;
      var left = Math.min(Math.max(4, e.clientX - tw / 2), window.innerWidth - tw - 4);
      var top = e.clientY - th - 14;
      if (top < 4) top = e.clientY + 20;
      tooltip.style.left = left + "px";
      tooltip.style.top = top + "px";
    });
    window.addEventListener("pointerup", function () {
      if (!showing) return;
      showing = false;
      tooltip.style.display = "none";
      tooltip.style.whiteSpace = "";
      tooltip.style.maxWidth = "";
    });
  });

  // Table cards (Configuration/Statistics) declare a height assuming every
  // row is exactly 28px, but Plotly expands any row whose cell text wraps
  // (e.g. a long "Worst Trade" summary) past that -- so the declared figure
  // height can undershoot the real content, landing the last row's
  // hard-cornered cell rect inside .table-wrap's 8px rounded corner and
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
    var lastRowBottom = Math.ceil(maxBottom);
    // Just enough clearance to keep the last row's square cell corners out of
    // .table-wrap's 8px rounded-corner clip region (see .table-wrap CSS) --
    // any more than that shows up as visible dead space between the last row
    // and the card's rounded border, which is exactly the defect this was
    // meant to avoid on the other end.
    var newHeight = lastRowBottom + 9;
    var wrap = gd.closest(".table-wrap");
    // .table-wrap has no explicit height in its own CSS (it's meant to
    // auto-size to fit gd), but its computed height stays stuck at whatever
    // it first measured even after gd (and every one of gd's own internal
    // containers) genuinely grows taller via relayout -- so it's set
    // directly here rather than trusted to follow gd's new size on its own.
    Plotly.relayout(gd, { height: newHeight }).then(function () {
      gd.style.height = newHeight + "px";
      if (!wrap) return;
      wrap.style.height = newHeight + "px";
      // Plotly's table cell border only has per-COLUMN control (confirmed
      // empirically -- a flat width/color array maps one entry per column,
      // never per row), so there's no direct way to ask it not to draw the
      // last row's own bottom gridline. Covering it with a plain rect in the
      // card's own background color is the only reliable way to make it not
      // appear, short of reimplementing table borders from scratch.
      wrap.style.position = "relative";
      var mask = document.createElement("div");
      mask.style.cssText = "position:absolute; left:0; right:0; pointer-events:none; background:var(--surface);";
      mask.style.top = (lastRowBottom - 1) + "px";
      mask.style.height = (newHeight - lastRowBottom + 1) + "px";
      wrap.appendChild(mask);
    });
  }

  document.querySelectorAll(".table-wrap .plotly-graph-div").forEach(fitTableHeight);
})();
"""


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
    actually zoomed in -- dragmode only flips to "pan" at that point too (see
    _INTERACTION_SCRIPT), since at the default, fully-zoomed-out view there's
    nothing to pan into and a press there is still just the tooltip gesture,
    same as the other two charts.
    """

    def __init__(
        self, result: BacktestResult, symbol_info: dict[str, SymbolInfo] | None = None, description: str | None = None
    ) -> None:
        self.result = result
        # Best-effort company/fund name + exchange per traded symbol, shown
        # next to the ticker in the header's symbol pills (see
        # _symbol_pill_html) -- optional and purely cosmetic, so a symbol
        # missing from this dict (or the dict being omitted entirely) just
        # renders that pill as a bare ticker, same as before this existed.
        self.symbol_info = symbol_info or {}
        # Free-text blurb (e.g. "what this regime does and why"), author-
        # supplied via a config's own [report] description -- None (the
        # default) renders no Description card at all, same as any other
        # optional report element here. When present it still renders inside
        # the SAME collapsible qc-section every other card uses (see
        # to_html), so "don't want to see it" is just clicking its own
        # chevron closed -- no separate show/hide mechanism needed.
        self.description = description
        # Which Theme the figure-building methods below currently read
        # colors from -- to_html() below builds the whole card list once per
        # theme (light embedded directly, dark extracted as Plotly.react-
        # ready JSON for the settings toggle), flipping this between the two
        # builds rather than threading a theme param through every method.
        self.theme = LIGHT_THEME

    def _build_sections(
        self,
    ) -> tuple[
        list[tuple[str, list[tuple[str | None, go.Figure, list[tuple[str, str, str]]]]]],
        list[tuple[str, go.Figure]],
    ]:
        """Every Plotly figure in the report, built using whichever theme is
        currently set on self.theme. Called twice by to_html() (once per
        theme) since Plotly bakes color values into each figure's own JSON
        at construction time -- there's no way to build one figure and
        re-skin it after the fact the way the page's CSS can.

        Each graph section is (label, items). Equity/Drawdown always carry
        exactly one (None, fig, legend_items) entry -- there's no symbol
        concept for those, so item-label stays None. Price always carries
        one (symbol, fig, legend_items) entry PER symbol -- a real symbol
        name, never None, whether there's one traded symbol or several --
        so to_html() always has what it needs to show that symbol's
        company/fund name + exchange under the Price header (see
        _symbol_title_html), and only switches to the accordion layout
        once there's more than one item to show."""
        r = self.result
        graph_sections: list[tuple[str, list[tuple[str | None, go.Figure, list[tuple[str, str, str]]]]]] = []
        price_items = [(symbol, *self._price_figure(symbol)) for symbol in r.symbols]
        graph_sections.append(("Equity", [(None, *self._equity_figure())]))
        graph_sections.append(("Price", price_items))
        graph_sections.append(("Drawdown", [(None, *self._drawdown_figure())]))
        tables = [("Configuration", self._config_table()), ("Statistics", self._stats_table())]
        return graph_sections, tables

    def to_html(self, path: Path, open_browser: bool = False) -> Path:
        r = self.result

        self.theme = LIGHT_THEME
        light_sections, light_tables = self._build_sections()
        self.theme = DARK_THEME
        dark_sections, dark_tables = self._build_sections()
        self.theme = LIGHT_THEME  # restore the default in case this instance is reused

        # Every chart/table gets an explicit, stable div_id so the settings
        # toggle's JS can find each one and swap in its matching entry from
        # this dict via Plotly.react -- Plotly.py's own auto-generated id
        # (the default when div_id isn't passed) is otherwise random per
        # render and impossible to predict from Python. Both themes' JSON
        # are embedded (not just dark's), so switching either direction is
        # a symmetric "react to this theme's absolute JSON" -- simpler and
        # more robust than trying to snapshot/restore live DOM state for
        # light specifically.
        light_theme_json: dict[str, str] = {}
        dark_theme_json: dict[str, str] = {}
        cards = [_header_card_html(r)]
        is_tactical_allocation = isinstance(r.strategy, TacticalAllocationStrategy)
        if self.description or is_tactical_allocation:
            desc_header = _section_header_html(html.escape("Description"))
            # Diagram (auto-derived from the strategy's own states, always
            # in sync -- see _allocation_pipeline_html) comes first, the
            # author's own free-text description (if any) below it -- the
            # shape at a glance, then the why in prose.
            pipeline_html = _allocation_pipeline_html(r.strategy) if is_tactical_allocation else ""
            desc_text_html = (
                f'<p class="qc-description-text">{html.escape(self.description).replace(chr(10), "<br>")}</p>'
                if self.description
                else ""
            )
            cards.append(
                f'<div class="card qc-section">{desc_header}'
                f'<div class="qc-section-body">{pipeline_html}{desc_text_html}</div></div>'
            )

        for i, ((label, items), (_, dark_items)) in enumerate(zip(light_sections, dark_sections)):
            is_price = label == "Price"
            # Equity gets the same real hover+zoom/pan treatment as Price
            # (see the matching dragmode/x_fixedrange=False in _equity_figure)
            # -- Drawdown stays press-and-hold + fixed-range, unchanged.
            is_equity = label == "Equity"
            mode_attr = ' data-qc-mode="hover"' if is_price or is_equity else ""
            # Drawdown gets the date jump even though it has no zoom controls
            # of its own -- the jump is a synced, page-wide move (see
            # applyJumpRange in _INTERACTION_SCRIPT), so offering it there is
            # what keeps this card usable as the entry point to a period
            # rather than only ever a passive follower of the other two.
            if is_price:
                controls_html = f"{_VIEW_TOGGLE_HTML}{_DATE_JUMP_HTML}{_ZOOM_CONTROLS_HTML}"
            elif is_equity:
                controls_html = (
                    f"{_EQUITY_VIEW_TOGGLE_HTML}{_EQUITY_PERIOD_TOGGLE_HTML}"
                    f"{_DATE_JUMP_HTML}{_ZOOM_CONTROLS_HTML}"
                )
            else:
                controls_html = f"{_DATE_JUMP_HTML}{_RESET_ONLY_HTML}"

            if len(items) == 1:
                # Equity, Drawdown, or Price for a single-symbol backtest --
                # one plain card, no accordion.
                item_label, fig, legend_items = items[0]
                _, dark_fig, _ = dark_items[0]
                div_id = f"qc-plot-{i}-0"
                frag = fig.to_html(full_html=False, include_plotlyjs=False, config=_CHART_CONFIG, div_id=div_id)
                light_theme_json[div_id] = fig.to_json()
                dark_theme_json[div_id] = dark_fig.to_json()
                legend_html = _legend_row_html(legend_items)
                # Price's item_label is always a real symbol (see
                # _build_sections) -- shown as its own line right under the
                # "Price" header and above the legend/chart, same spot a
                # multi-symbol accordion item's header occupies. Equity/
                # Drawdown have no symbol concept (item_label stays None
                # there), so no such line for those.
                identity_html = (
                    f'<div class="qc-price-identity">{_symbol_title_html(item_label, self.symbol_info.get(item_label))}</div>'
                    if item_label is not None
                    else ""
                )
                # "lines-event" (Equity only) vs plain "lines" (Drawdown) --
                # distinct kinds, not a runtime check inside the readout JS,
                # because the readout's height must be decided once at
                # build time (see the CSS rule for each) to stay fixed and
                # jitter-free -- Drawdown has no Action trace to show, ever,
                # so it never reserves the extra line's height Equity does.
                readout_kind = "price" if is_price else "lines-event" if is_equity else "lines"
                readout_html = (
                    f'<div class="qc-readout" id="{div_id}-readout" '
                    f'data-qc-readout-kind="{readout_kind}"></div>'
                )
                body = f'<div class="qc-section-body">{identity_html}{legend_html}{readout_html}{frag}</div>'
                header = _section_header_html(html.escape(label), controls_html)
                cards.append(f'<div class="card qc-section qc-chart-card"{mode_attr}>{header}{body}</div>')
            else:
                # Multi-symbol Price -- one accordion item per symbol, each
                # titled with its own ticker + company/fund name + exchange
                # (best-effort, see _symbol_title_html), since the outer
                # "Price" card built below already carries the generic
                # section label. More than 2 symbols (a wide traded universe,
                # e.g. every rotation candidate) starts each item COLLAPSED --
                # otherwise the page opens to that many full-height charts
                # already expanded, all before Equity/Drawdown/the tables are
                # even reached. The outer "Price" card itself stays expanded
                # either way; only the per-symbol items collapse. Safe even
                # though a collapsed chart initializes while display:none --
                # the SAME Plotly.Plots.resize-on-expand guard the toggle
                # click handler already has for that (see its own comment)
                # covers "started collapsed" exactly like "collapsed later."
                collapse_items_by_default = len(items) > 2
                collapsed_class = " qc-section--collapsed" if collapse_items_by_default else ""
                item_cards = []
                for j, ((item_label, fig, legend_items), (_, dark_fig, _)) in enumerate(zip(items, dark_items)):
                    div_id = f"qc-plot-{i}-{j}"
                    frag = fig.to_html(full_html=False, include_plotlyjs=False, config=_CHART_CONFIG, div_id=div_id)
                    light_theme_json[div_id] = fig.to_json()
                    dark_theme_json[div_id] = dark_fig.to_json()
                    legend_html = _legend_row_html(legend_items)
                    item_title = _symbol_title_html(item_label, self.symbol_info.get(item_label))
                    header = _section_header_html(item_title, controls_html)
                    readout_html = f'<div class="qc-readout" id="{div_id}-readout" data-qc-readout-kind="price"></div>'
                    body = f'<div class="qc-section-body">{legend_html}{readout_html}{frag}</div>'
                    item_cards.append(
                        f'<div class="qc-accordion-item qc-section qc-chart-card{collapsed_class}"{mode_attr}>{header}{body}</div>'
                    )
                outer_header = _section_header_html(html.escape(label))
                cards.append(
                    f'<div class="card qc-section">{outer_header}'
                    f'<div class="qc-section-body"><div class="qc-accordion">{"".join(item_cards)}</div></div>'
                    "</div>"
                )

        # Orders: a plain HTML table (not a Plotly go.Table like Configuration/
        # Statistics below) -- a long-running strategy can rack up hundreds of
        # fills, and paginating a real HTML table handles that far better than
        # a Plotly Table (no built-in pagination/virtualization, gets unwieldy
        # past a couple dozen rows). Placed before Configuration/Statistics.
        # Same collapsed-by-default treatment as those -- reference detail,
        # not the main thing a report is opened to look at.
        orders_header = _section_header_html(html.escape("Orders"), _ORDERS_REASON_TOGGLE_HTML)
        cards.append(
            f'<div class="card qc-section qc-section--collapsed">{orders_header}'
            f'<div class="qc-section-body">{_orders_table_html(r.trades)}</div></div>'
        )

        for i, ((label, fig), (_, dark_fig)) in enumerate(zip(light_tables, dark_tables)):
            div_id = f"qc-table-{i}"
            frag = fig.to_html(full_html=False, include_plotlyjs=False, config=_CHART_CONFIG, div_id=div_id)
            light_theme_json[div_id] = fig.to_json()
            dark_theme_json[div_id] = dark_fig.to_json()
            header = _section_header_html(html.escape(label))
            # Configuration/Statistics start collapsed -- both are reference
            # detail, not the main thing a report is opened to look at (unlike
            # Price/Equity/Drawdown); the existing collapse mechanism already
            # handles a chart/table starting inside a display:none container
            # (see the qc-section-toggle click handler's Plotly.Plots.resize).
            cards.append(
                f'<div class="card qc-section qc-section--collapsed">{header}'
                f'<div class="qc-section-body"><div class="table-wrap">{frag}</div></div></div>'
            )

        # Each value is already a complete, valid JSON figure document (from
        # Figure.to_json()) -- string-joined into one JS object literal
        # keyed by div_id, rather than round-tripped through json.dumps,
        # which would choke on the numpy arrays Plotly's own encoder already
        # knows how to serialize.
        def theme_data_js(theme_json: dict[str, str]) -> str:
            return "{" + ",".join(f'"{div_id}":{json_str}' for div_id, json_str in theme_json.items()) + "}"

        theme_data_js_blob = (
            '{"light":' + theme_data_js(light_theme_json) + ',"dark":' + theme_data_js(dark_theme_json) + "}"
        )

        page = _PAGE_TEMPLATE.format(
            title=f"{'-'.join(r.symbols)} backtest",
            theme_css=_theme_css_block(),
            plotlyjs=pyo.get_plotlyjs(),
            cards="\n".join(cards),
            global_datejump=_GLOBAL_DATE_JUMP_HTML,
            theme_data=theme_data_js_blob,
            interaction_script=_INTERACTION_SCRIPT,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page, encoding="utf-8")
        if open_browser:
            webbrowser.open(path.resolve().as_uri())
        return path

    def _price_figure(self, symbol: str) -> tuple[go.Figure, list[tuple[str, str, str]]]:
        r = self.result
        theme = self.theme
        secondary = r.secondary_indicators_by_symbol.get(symbol, {})
        # A real second row (TradingView-style), not an overlay sharing the
        # price axis -- an oscillator's own 0-100 scale has nothing in common
        # with price's $ scale, so overlaying it on the same plot area either
        # squashes price flat or makes the oscillator unreadable regardless of
        # opacity/line-weight tricks (confirmed empirically). shared_xaxes=True
        # keeps this row's x-range locked to the price row's (zoom/pan on
        # either propagates to both -- confirmed empirically: a plain
        # Plotly.relayout({"xaxis.range": [...]}) on the price row's x-axis
        # alone already updates row 2's visible range too, no separate JS
        # needed). Every trace added below via a plain fig.add_trace(...)/
        # _add_line(...) with no row/col (i.e. every existing call, unchanged)
        # still lands correctly on row 1 -- confirmed empirically -- so this
        # only needs new code for whatever explicitly targets row 2.
        fig = (
            make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.715, 0.285], vertical_spacing=0.06)
            if secondary
            else go.Figure()
        )
        legend_items: list[tuple[str, str, str]] = []
        # Trace `name` stays "{symbol} price" (read directly by
        # _INTERACTION_SCRIPT's Line/Candles toggle and tooltip logic, via
        # its " price"/" candles" suffix) -- only the LEGEND chip's display
        # label is simplified to plain "Price", since the symbol identity
        # is already shown once, prominently, in this card's own header
        # (see _symbol_title_html) and doesn't need repeating here too.
        _add_line(fig, r.raw_price_by_symbol[symbol].index, r.raw_price_by_symbol[symbol],
                  f"{symbol} price", theme.ink_secondary, width=1.5)
        legend_items.append(("Price", theme.ink_secondary, "line"))
        # Hidden by default (visible=False) -- the Line/Candles toggle buttons
        # (_VIEW_TOGGLE_HTML) flip this trace and the price line's visibility
        # via Plotly.restyle; drawn before the indicator lines so those (e.g.
        # an SMA) render on top of the candles, same as over the price line.
        ohlc = r.ohlc_by_symbol[symbol]
        fig.add_trace(go.Candlestick(
            x=ohlc.index, open=ohlc["open"], high=ohlc["high"], low=ohlc["low"], close=ohlc["close"],
            name=f"{symbol} candles", visible=False, hoverinfo="none", meta=",.2f",
            increasing=dict(line=dict(color=theme.status_good), fillcolor=theme.status_good),
            decreasing=dict(line=dict(color=theme.status_critical), fillcolor=theme.status_critical),
        ))
        indicator_names = []
        color_index = 0
        for name, series in r.indicators_by_symbol.get(symbol, {}).items():
            color = theme.categorical[color_index % len(theme.categorical)]
            color_index += 1
            _add_line(fig, series.index, series, name, color)
            legend_items.append((name, color, "line"))
            indicator_names.append(name)
        reference_lines = r.strategy.secondary_indicator_reference_lines(symbol)
        # Its own independent counter (starting at 0, not continuing from
        # color_index above) -- a secondary indicator (e.g. RSI, shown on
        # EVERY symbol's panel per ComposerHolyGrailStrategy) would otherwise
        # land on a DIFFERENT color depending on how many primary indicators
        # (e.g. TQQQ's own SMA(200)/SMA(20)) happened to run first on that
        # particular symbol's panel -- confirmed as a real, confusing bug:
        # RSI rendered orange on TQQQ (2 SMAs ahead of it) but blue on every
        # other symbol (0 SMAs ahead of it), despite being the exact same
        # indicator everywhere. Fixed at 0 (blue) applied consistently
        # everywhere -- a same-color collision with TQQQ's own SMA(200)
        # line is a smaller cost than the previous inconsistency, and this
        # is the color already familiar from every OTHER symbol's panel.
        secondary_color_index = 0
        for name, series in secondary.items():
            color = theme.categorical[secondary_color_index % len(theme.categorical)]
            secondary_color_index += 1
            _add_line(fig, series.index, series, name, color, width=1.5, row=2, col=1)
            legend_items.append((name, color, "line"))
            indicator_names.append(name)
            for value, label in reference_lines.get(name, []):
                # Just the threshold's own value (e.g. "79"), not a semantic
                # name like "Overheat" -- reads like an extra permanent axis
                # tick rather than an editorial annotation.
                fig.add_hline(
                    y=value, row=2, col=1, line_dash="dot", line_width=1, line_color=theme.axis_line,
                    annotation_text=label, annotation_position="left",
                    annotation_font=dict(family=FONT_FAMILY, size=10, color=theme.ink_muted),
                )
        symbol_trades = [t for t in r.trades if t.symbol == symbol]
        legend_items += _add_trade_markers(fig, symbol_trades, ohlc, theme)
        # Figure-level `meta` (distinct from each trace's own `meta`, which
        # carries only a value-format spec -- see _add_line) smuggles two
        # pieces of per-bar tooltip data into _INTERACTION_SCRIPT:
        # - slopeTraces: which indicator lines get a bar-over-bar slope
        #   value shown next to them (every one added above, e.g. any SMA --
        #   generic so a future indicator gets this for free); never the raw
        #   price line itself, which isn't a rolling/derived value.
        # - trades: each trade's [entry, exit] window as integer bar
        #   POSITIONS (not timestamps) into this symbol's own price index --
        #   deliberately not dates/ms, so there's no risk of a timezone or
        #   date-string-format mismatch between Python and however Plotly
        #   happens to serialize a pd.Timestamp; the tooltip JS already
        #   computes the same kind of integer bar index for whichever trace
        #   (price line or candlestick) is currently visible, so comparing
        #   index-to-index needs no shared date representation at all.
        price_index = r.price_by_symbol[symbol].index
        # Built from symbol_trades (the SAME list, in the same order, that
        # _add_trade_markers just laid its Buy/Sell traces out from) rather
        # than re-filtering r.trades again -- each marker point carries its
        # own position into this list as trace-level meta.tradeIdx, which is
        # only meaningful while the two orders stay identical by construction.
        trade_windows = [
            {
                "startIdx": price_index.get_loc(t.entry_date),
                "endIdx": (
                    price_index.get_loc(t.exit_date) if t.exit_date is not None else len(price_index) - 1
                ),
                # entryPrice/exitPrice/shares here are the raw/as-traded
                # values (see trade.py), NOT Trade.entry_price/exit_price/
                # shares -- this chart's price line and candlestick are both
                # raw-scale too (see raw_price_by_symbol/ohlc_by_symbol), so
                # gainPercent/profit computed against these below (JS) stay
                # scale-matched with whatever's actually plotted. pnl/
                # returnPercent are unaffected -- those are pre-computed in
                # walk.py on the adjusted scale, exactly correct regardless
                # of what's displayed here, never recomputed in JS.
                "entryPrice": t.raw_entry_price,
                "shares": t.raw_shares,
                # Raw fields (not just entryPrice/shares above) -- the fixed
                # readout box below builds its OWN formatting independent of
                # hover_entry/hover_exit's pre-rendered HTML (which the
                # floating bubble's marker hovertext still uses, untouched),
                # so it needs the underlying numbers/strings directly rather
                # than scraping them back out of already-rendered markup.
                "entryReason": t.entry_explanation,
                "exitPrice": t.raw_exit_price,
                "exitType": t.exit_reason,
                "exitReason": t.exit_explanation,
                "pnl": t.pnl,
                "returnPercent": t.return_percent,
            }
            for t in symbol_trades
        ]
        fig.update_layout(meta={"trades": trade_windows, "slopeTraces": indicator_names})
        # dragmode starts disabled (the default view is fully zoomed out, so
        # there's nothing to pan into -- leaving pan armed there let Plotly's
        # own mousedown handling swallow the press-and-hold tooltip gesture).
        # _INTERACTION_SCRIPT flips it to "pan" once the chart is actually
        # zoomed in (press-and-drag then shifts the visible x-range and simply
        # leaves it there on release, which is Plotly's native pan behavior),
        # and back to disabled on reset. Zoom +/-/reset buttons are wired up
        # via _ZOOM_CONTROLS_HTML.
        fig.update_layout(**_layout_kwargs(theme, dragmode=False, height=520 if secondary else 408))
        fig.update_yaxes(tickprefix="$")
        # y stays fixedrange=True: Plotly has no real "drag the axis margin to
        # zoom just that axis" feature built in (confirmed empirically -- it
        # doesn't do anything on its own), so that gesture and the Y auto-fit
        # are both fully custom in _INTERACTION_SCRIPT, driven by manual
        # Plotly.relayout calls that don't need y unfixed to work. Leaving y
        # fixed here just keeps Plotly's own dragmode="pan" from also (badly)
        # 2D-panning y during a main-area drag.
        _style_axes(fig, theme, x_fixedrange=False)
        if secondary:
            # update_yaxes()/_style_axes() above apply to every row by default
            # (row/col omitted) -- this re-specifies row 2 afterward, row/col-
            # scoped this time, overriding the "$"-prefixed price styling that
            # just landed on it with its own fixed [0, 100] oscillator scale.
            # fixedrange=True here (like row 1's y) since the same manual
            # Plotly.relayout-driven zoom/auto-fit in _INTERACTION_SCRIPT
            # only ever targets row 1's y (an oscillator's range is always
            # [0, 100] by definition -- nothing to zoom).
            fig.update_yaxes(
                range=[0, 100], row=2, col=1, tickprefix="", showgrid=False, zeroline=False,
                fixedrange=True, gridcolor=theme.gridline, zerolinecolor=theme.axis_line,
                tickfont=dict(family=FONT_FAMILY, color=theme.ink_muted, size=11),
                linecolor=theme.axis_line,
            )
            # Only row 2 (the bottom-most) shows date labels -- row 1's own
            # would otherwise duplicate them immediately above row 2's.
            fig.update_xaxes(showticklabels=False, row=1, col=1)
        # Candlestick traces auto-enable Plotly's own rangeslider mini-map --
        # not asked for, and it'd fight/duplicate our own zoom +/-/reset and
        # drag-to-pan controls.
        fig.update_xaxes(rangeslider_visible=False)
        return fig, legend_items

    def _equity_figure(self) -> tuple[go.Figure, list[tuple[str, str, str]]]:
        r = self.result
        theme = self.theme
        fig = go.Figure()
        strategy_label = _strategy_label(r)
        legend_items: list[tuple[str, str, str]] = [(strategy_label, theme.categorical[0], "line")]
        holdings_customdata = _equity_holdings_customdata(r.strategy_equity, r.trades, r.price_by_symbol)
        _add_line(fig, r.strategy_equity.index, r.strategy_equity, strategy_label, theme.categorical[0],
                  width=3, customdata=holdings_customdata)
        # Same "SPY" label match as computeLinesReadout's own S&P chip --
        # the period candles' customdata (see _equity_period_candles) uses
        # it for the "vs S&P" comparison in each bucket's summary.
        spy_benchmark = next((b for b in r.benchmarks if "SPY" in b.label.upper()), None)
        _add_equity_candles(
            fig, r.strategy_equity, r.trades, spy_benchmark.equity if spy_benchmark else None, theme,
            r.strategy_contributions, spy_benchmark.contributions if spy_benchmark else None,
        )
        for i, bench in enumerate(r.benchmarks, start=1):
            color = theme.categorical[i % len(theme.categorical)]
            _add_line(fig, bench.equity.index, bench.equity, bench.label, color, dash="dot")
            legend_items.append((bench.label, color, "line"))
        legend_items += _add_equity_action_markers(fig, r.trades, r.strategy_equity, theme)
        # dragmode/x_fixedrange follow the exact same convention as
        # _price_figure -- hover mode + real zoom/pan (see the matching
        # is_equity gate in to_html()), not the press-and-hold-only,
        # fixed-range treatment Drawdown still uses.
        fig.update_layout(**_layout_kwargs(theme, dragmode=False))
        fig.update_yaxes(tickprefix="$")
        _style_axes(fig, theme, x_fixedrange=False)
        # Same as _price_figure's own candlestick trace -- Plotly auto-
        # enables its own rangeslider mini-map underneath the chart whenever
        # ANY candlestick trace exists in the figure, regardless of that
        # trace's own visibility (all four period candles here start
        # hidden, see _add_equity_candles, but the rangeslider default
        # doesn't check that) -- not asked for, and it'd fight/duplicate
        # our own zoom +/-/reset and drag-to-pan controls.
        fig.update_xaxes(rangeslider_visible=False)
        return fig, legend_items

    def _drawdown_figure(self) -> tuple[go.Figure, list[tuple[str, str, str]]]:
        r = self.result
        theme = self.theme
        fig = go.Figure()
        strategy_label = _strategy_label(r)
        legend_items: list[tuple[str, str, str]] = [(strategy_label, theme.categorical[0], "line")]
        strategy_dd = r.strategy_equity / r.strategy_equity.cummax() - 1.0
        _add_line(fig, strategy_dd.index, strategy_dd, strategy_label, theme.categorical[0], width=1.5,
                  fill="tozeroy", fillcolor=_with_alpha(theme.categorical[0], 0.12), value_format=".2%")
        for i, bench in enumerate(r.benchmarks, start=1):
            color = theme.categorical[i % len(theme.categorical)]
            bench_dd = bench.equity / bench.equity.cummax() - 1.0
            _add_line(fig, bench_dd.index, bench_dd, bench.label, color, width=1.5, dash="dot",
                      value_format=".2%")
            legend_items.append((bench.label, color, "line"))
        fig.update_layout(**_layout_kwargs(theme, yaxis_title="Drawdown"))
        fig.update_yaxes(tickformat=".0%")
        _style_axes(fig, theme)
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
            (
                "Cash Yield (Annualized)",
                "None" if r.cash_yield_percent is None else f"{r.cash_yield_percent:.1f}%/year",
            ),
            (
                "Contribution",
                "None" if not r.contribution_amount
                else f"${r.contribution_amount:,.2f} / {r.contribution_frequency}",
            ),
            # ';' between benchmarks, not ',' -- each label already has its
            # own comma-joined symbol list, so joining multiple with ','
            # too reads as one long ambiguous run of comma-separated items.
            ("Benchmarks", "; ".join(b.label for b in r.benchmarks) or "None"),
        ]
        rows += _strategy_param_rows(r.strategy)
        rows.append(("Report Generated", r.generated_at.strftime("%Y-%m-%d %H:%M:%S")))
        return _key_value_table(rows, "Configuration", self.theme)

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

        theme = self.theme
        n_rows = len(all_rows)
        table = go.Table(
            header=dict(
                values=[f"<b>{h}</b>" for h in headers], fill_color=theme.header_bg,
                font=dict(family=FONT_FAMILY, size=14, color=theme.ink_primary), align="left", height=34,
                line=dict(color=theme.border, width=0.5),
            ),
            cells=dict(
                values=cell_values, fill_color="rgba(0,0,0,0)",
                font=dict(family=FONT_FAMILY, size=13.5, color=theme.ink_secondary), align="left", height=28,
                line=dict(color=theme.border, width=0.5),
            ),
        )
        fig = go.Figure(data=[table])
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=0, b=0),
            height=34 + n_rows * 28 + TABLE_BOTTOM_PAD, font=dict(family=FONT_FAMILY),
        )
        return fig


_EXIT_REASON_LABELS = {"signal": "Signal", "stop_loss": "Stop-Loss", "trailing_stop": "Trailing Stop"}


_ORDERS_PAGE_SIZE = 20


def _orders_table_html(trades: list[Trade]) -> str:
    """One row per individual fill (a Trade's entry AND exit, not one row per
    round trip) across every symbol, sorted chronologically like a real
    order blotter -- modeled after QuantConnect's Orders tab (Date Time /
    Symbol / Type / Price / Quantity / Status / Tag), including its
    first/prev/page-number/next/last pager (see the qc-orders-pager wiring
    in _INTERACTION_SCRIPT) -- a strategy with hundreds of fills is genuinely
    unwieldy as one long scrolling table. An open trade (no exit yet)
    contributes only its entry row -- there's no sell fill to show yet."""
    rows = []
    for t in trades:
        # P&L is only realized at exit -- a Buy alone hasn't made or lost
        # anything yet, so it's blank there and only ever populated on the
        # matching Sell row, same "% then $" order already used in this
        # chart's own trade tooltips (see hover_exit). Reason reuses the
        # SAME entry_explanation/exit_explanation + _trim_explanation
        # already shown in this chart's own trade-marker tooltips (see
        # hover_entry/hover_exit below) -- same text, just also surfaced as
        # its own column here for anyone scanning the blotter rather than
        # hovering each marker one at a time.
        rows.append((
            t.entry_date, t.symbol, "Buy Market", t.raw_entry_price, t.raw_shares, "",
            _trim_explanation(t.entry_explanation), t.equity_at_entry, "",
        ))
        if t.exit_date is not None:
            color = "var(--status-good)" if t.pnl >= 0 else "var(--status-critical)"
            sign = "+" if t.pnl >= 0 else "-"
            pnl_html = (
                f'<span style="color:{color}">{t.return_percent:+.1f}% '
                f"&nbsp; {sign}${abs(t.pnl):,.2f}</span>"
            )
            rows.append((
                t.exit_date, t.symbol, "Sell Market", t.raw_exit_price, -t.raw_shares,
                _EXIT_REASON_LABELS.get(t.exit_reason, ""), _trim_explanation(t.exit_explanation),
                t.equity_at_exit, pnl_html,
            ))
    rows.sort(key=lambda row: row[0])

    body_rows = []
    for date, symbol, order_type, price, quantity, tag, reason, equity, pnl_html in rows:
        side_cls = "qc-orders-buy" if quantity >= 0 else "qc-orders-sell"
        # data-date (not data-page) -- pagination is recomputed in JS from
        # whatever order the rows are CURRENTLY in, since that order changes
        # whenever the Date header's sort is toggled (see _INTERACTION_SCRIPT).
        # A plain ISO string sorts correctly with ordinary string comparison,
        # so JS never needs to parse it into a real Date.
        body_rows.append(
            f'<tr class="{side_cls}" data-date="{date:%Y-%m-%d}">'
            f"<td>{date:%Y-%m-%d}</td>"
            f'<td class="qc-orders-symbol">{html.escape(symbol)}</td>'
            f'<td class="qc-orders-type">{order_type}</td>'
            f"<td>${price:,.2f}</td>"
            f"<td>{quantity:+,.2f}</td>"
            f"<td>Filled</td>"
            f"<td>{tag}</td>"
            f'<td class="qc-orders-reason">{reason}</td>'
            f"<td>${equity:,.2f}</td>"
            f"<td>{pnl_html}</td>"
            "</tr>"
        )
    # Only the Date column is sortable (the ability being added here is
    # specifically "latest first" vs "oldest first") -- every other header
    # stays a plain <th>. qc-orders-sort-arrow starts pointing up (oldest
    # first, matching the rows' own initial chronological order above);
    # _INTERACTION_SCRIPT flips both the arrow and the actual row order on
    # click.
    date_header = (
        '<th class="qc-orders-sortable" data-sort="date">Date'
        '<span class="qc-orders-sort-arrow">&#8593;</span></th>'
    )
    headers = date_header + "".join(
        f"<th>{h}</th>" for h in ["Symbol", "Type", "Price", "Quantity", "Status", "Tag"]
    ) + '<th class="qc-orders-reason">Reason</th><th>Equity</th><th>P&amp;L</th>'
    total_pages = max(1, math.ceil(len(rows) / _ORDERS_PAGE_SIZE))
    pager = (
        '<div class="qc-pager">'
        '<span class="qc-pager-btn" data-page-action="first" title="First page">|&#10094;</span>'
        '<span class="qc-pager-btn" data-page-action="prev" title="Previous page">&#10094;</span>'
        '<span class="qc-pager-label">Page</span>'
        '<input class="qc-pager-input" type="number" min="1" value="1">'
        f'<span class="qc-pager-label">of <span class="qc-pager-total">{total_pages}</span></span>'
        '<span class="qc-pager-btn" data-page-action="next" title="Next page">&#10095;</span>'
        '<span class="qc-pager-btn" data-page-action="last" title="Last page">&#10095;|</span>'
        "</div>"
    )
    return (
        '<div class="qc-orders-wrap"><table class="qc-orders-table">'
        f"<thead><tr>{headers}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>{pager}"
    )


def _add_line(fig: go.Figure, x, y, name: str, color: str, width: float = 2, dash: str | None = None,
              fill: str | None = None, fillcolor: str | None = None, value_format: str = ",.2f",
              row: int | None = None, col: int | None = None, customdata: list | None = None,
              opacity: float | None = None) -> None:
    # hoverinfo="none" suppresses Plotly's own popup but (per Plotly semantics,
    # unlike "skip") still fires plotly_hover with point data -- the press-and-hold
    # tooltip in _INTERACTION_SCRIPT reads that data to build one merged bubble.
    # `meta` smuggles the value's format spec through to that JS. row/col target a
    # specific make_subplots row (e.g. an oscillator on its own subplot below price
    # -- see Signals.secondary_indicators) -- every existing call site leaves these
    # at the default None, unchanged (a plain top-level trace add, same as before).
    # customdata: per-point structured data smuggled through for the readout bar
    # to read directly (see the Equity strategy line's holdings info in
    # _equity_figure/computeLinesReadout) -- every other call site leaves it at
    # the default None, unchanged.
    # opacity is trace-level (Plotly fades the whole rendered line), not baked
    # into `color` as an rgba string -- so `line.color` stays the plain solid
    # hex the readout bar's color dot (and the legend chip) read directly,
    # while the chart itself still renders faded (see the Equity strategy
    # line in _equity_figure, the only caller that sets this).
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name=name, line=dict(color=color, width=width, dash=dash),
        fill=fill, fillcolor=fillcolor, opacity=opacity,
        hoverinfo="none", meta=value_format, customdata=customdata,
    ), row=row, col=col)


def _key_value_table(rows: list[tuple[str, str]], title: str, theme: Theme) -> go.Figure:
    table = go.Table(
        columnwidth=[260, 380],
        header=dict(
            values=[f"<b>{title}</b>", "<b>Value</b>"], fill_color=theme.header_bg,
            font=dict(family=FONT_FAMILY, size=14, color=theme.ink_primary), align="left", height=34,
            line=dict(color=theme.border, width=0.5),
        ),
        cells=dict(
            values=[[label for label, _ in rows], [value for _, value in rows]],
            fill_color="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, size=13.5, color=[theme.ink_secondary, theme.ink_primary]),
            align="left", height=28, line=dict(color=theme.border, width=0.5),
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


def _format_duration(start: pd.Timestamp, end: pd.Timestamp) -> str:
    # Calendar-correct "Y years, D days" (like dateutil.relativedelta), not a
    # flat days_total/365 estimate -- years since the exact same
    # month/day-of-month, D = however many days are left over past that
    # anniversary. Only every mentions years at all once there's at least
    # one full year, and only mentions leftover days when there are any --
    # "6 years" not "6 years, 0 days", "196 days" not "0 years, 196 days".
    years = end.year - start.year

    def anniversary(y: int) -> pd.Timestamp:
        try:
            return start.replace(year=start.year + y)
        except ValueError:
            # start is Feb 29 and start.year + y isn't a leap year -- Feb 28
            # is the same one-day-early fallback date libraries use.
            return start.replace(year=start.year + y, day=28)

    if anniversary(years) > end:
        years -= 1
    days = (end - anniversary(years)).days

    def plural(n: int, unit: str) -> str:
        return f"{n} {unit}" if n == 1 else f"{n} {unit}s"

    if years > 0 and days > 0:
        return f"{plural(years, 'year')}, {plural(days, 'day')}"
    if years > 0:
        return plural(years, "year")
    return plural(days, "day")


_STRATEGY_NAME_ACRONYMS = {"sma", "ema", "wma", "vwap", "rsi", "macd", "atr", "cagr"}


def _format_strategy_headline(name: str) -> str:
    # "sma-threshold" -> "SMA Threshold" -- title-cases each word, except a
    # small set of finance acronyms that get fully upper-cased instead of
    # just their first letter.
    words = re.split(r"[-_\s]+", name.strip())
    return " ".join(w.upper() if w.lower() in _STRATEGY_NAME_ACRONYMS else w.capitalize() for w in words if w)


def _symbol_pill_html(symbol: str) -> str:
    # A circular monogram (first letter, same dark-square-with-light-letter
    # treatment as the QC mark outside the card) stands in for a real
    # per-symbol logo -- there's no logo data anywhere in a BacktestResult,
    # and most ETF tickers (e.g. QQQ) don't cleanly map to one anyway (QQQ's
    # actual issuer is Invesco, not "QQQ" itself), so a monogram is the one
    # option that's always available without a network call.
    initial = symbol[:1].upper() if symbol else "?"
    return f'<span class="header-pill"><span class="header-pill-icon">{initial}</span>{symbol}</span>'


def _symbol_title_html(symbol: str, info: SymbolInfo | None) -> str:
    # Company/fund name + exchange next to a symbol's own Price section
    # header (see to_html's accordion-item title-building) -- name/exchange
    # are best-effort (see SymbolInfo) and simply omitted, not shown as a
    # placeholder, whenever the lookup didn't have one, so a report
    # generated without symbol_info at all (or for a ticker Yahoo doesn't
    # recognize) still renders a normal ticker-only title. Three descending
    # emphasis levels, space-separated (no commas): ticker bold/primary,
    # name secondary, exchange most muted -- mirrors .card-title's own
    # existing weight/color for the ticker itself.
    parts = [f'<span class="card-title-symbol">{html.escape(symbol)}</span>']
    if info is not None:
        if info.name:
            parts.append(f'<span class="card-title-name">{html.escape(info.name)}</span>')
        if info.exchange:
            parts.append(f'<span class="card-title-exchange">{html.escape(info.exchange)}</span>')
    return "".join(parts)


def _trailing_stop_summary(trailing_stop: TrailingStop) -> str:
    if isinstance(trailing_stop, PercentTrailingStop):
        return f"Percent {trailing_stop.percent:.1f}%"
    if isinstance(trailing_stop, ChandelierTrailingStop):
        return f"Chandelier {trailing_stop.period} / {trailing_stop.multiplier:.1f}×ATR"
    if isinstance(trailing_stop, MilestoneGainCaptureTrailingStop):
        return (
            f"Milestone-Gain {trailing_stop.milestone_size_percent:.1f}% / "
            f"{trailing_stop.stop_above_prev_milestone_percent:.1f}%"
        )
    if isinstance(trailing_stop, GainCaptureTrailingStop):
        return f"Gain-Capture {trailing_stop.price_rise_percent:.1f}% / {trailing_stop.stop_rise_percent:.1f}%"
    return type(trailing_stop).__name__


def _trailing_stop_explanation(trailing_stop: TrailingStop) -> str:
    # Plain-English version of each class's own math, for the pill's native
    # title tooltip -- the two numbers alone (e.g. "10.0% / 0.5%") don't say
    # which is the milestone and which is the stop movement, or whether it's
    # continuous or milestone-based.
    if isinstance(trailing_stop, PercentTrailingStop):
        return f"Stop trails {trailing_stop.percent:.1f}% below the highest price reached since entry."
    if isinstance(trailing_stop, ChandelierTrailingStop):
        return (
            f"Stop = the highest high over the last {trailing_stop.period} bars, minus "
            f"{trailing_stop.multiplier:.1f}× the Average True Range over that same window."
        )
    if isinstance(trailing_stop, MilestoneGainCaptureTrailingStop):
        return (
            f"For every full {trailing_stop.milestone_size_percent:.1f}% peak gain since entry, the stop jumps "
            f"up {trailing_stop.stop_above_prev_milestone_percent:.1f}% above the PREVIOUS milestone's price "
            "-- a staircase, flat between milestones, not a smooth ramp."
        )
    if isinstance(trailing_stop, GainCaptureTrailingStop):
        return (
            f"For every {trailing_stop.price_rise_percent:.1f}% the price rises since entry, the stop "
            f"continuously rises {trailing_stop.stop_rise_percent:.1f}% -- a smooth ratio, not milestone-based."
        )
    return type(trailing_stop).__name__


def _reentry_policy_summary(reentry_policy: ReentryPolicy) -> str | None:
    # AlwaysReentryPolicy is the unrestricted default -- not worth a pill,
    # same reasoning as cli.py's filename tagging skipping it too.
    if isinstance(reentry_policy, AlwaysReentryPolicy):
        return None
    if isinstance(reentry_policy, StopLossCooldownReentryPolicy):
        return f"Stop-Loss Cooldown {reentry_policy.cooldown_bars} bars"
    if isinstance(reentry_policy, TrailingStopCooldownReentryPolicy):
        return f"Trailing-Stop Cooldown {reentry_policy.cooldown_bars} bars"
    if isinstance(reentry_policy, StopLossFreshConfirmationReentryPolicy):
        return "Stop-Loss Fresh-Confirm"
    if isinstance(reentry_policy, TrailingStopFreshConfirmationReentryPolicy):
        return "Trailing-Stop Fresh-Confirm"
    if isinstance(reentry_policy, StopLossRecoveryReentryPolicy):
        return f"Stop-Loss Recovery {reentry_policy.reentry_buffer_percent:.1f}%"
    if isinstance(reentry_policy, TrailingStopRecoveryReentryPolicy):
        milestones_suffix = (
            f" (milestone -{reentry_policy.milestones_back})" if reentry_policy.milestones_back else ""
        )
        return f"Trailing-Stop Recovery {reentry_policy.reentry_buffer_percent:.1f}%{milestones_suffix}"
    return type(reentry_policy).__name__


def _reentry_policy_explanation(reentry_policy: ReentryPolicy) -> str | None:
    # Plain-English version for the pill's press-and-hold info bubble (see
    # _config_pill_html) -- None (no pill title) for AlwaysReentryPolicy,
    # which never gets a pill at all, and Cooldown/Fresh-Confirm, whose
    # one-line summary is already fully self-explanatory.
    if isinstance(reentry_policy, StopLossRecoveryReentryPolicy):
        return (
            f"Blocks re-entry after a FIXED stop-loss exit until price closes at least "
            f"{reentry_policy.reentry_buffer_percent:.1f}% above the original BUYING price of the trade that "
            "got stopped out (the stop level itself is just a risk setting, not a price the market respects, "
            "so recovery is measured off entry price instead). A trailing-stop exit or a signal exit impose "
            "no restriction under this policy."
        )
    if isinstance(reentry_policy, TrailingStopRecoveryReentryPolicy):
        baseline_text = (
            "the trailing stop's own level at the moment it fired (the last ratcheted milestone)"
            if not reentry_policy.milestones_back
            else f"the stop level from {reentry_policy.milestones_back} milestone(s) back from the peak "
            "milestone reached -- a lower, easier-to-reclaim bar than the one that actually fired, saturating "
            "at the earliest milestone the trade DID reach (or Price, for a continuous trailing-stop mode with "
            "no milestones at all)"
        )
        return (
            f"Blocks re-entry after a TrailingStop exit until price closes at least "
            f"{reentry_policy.reentry_buffer_percent:.1f}% above {baseline_text} -- that level DOES reflect real "
            "recent price structure, unlike a fixed stop-loss. A fixed stop-loss exit or a signal exit impose "
            "no restriction under this policy."
        )
    return None


def _config_pill_html(label: str, value: str, title: str | None = None) -> str:
    # `title` doubles as both a plain-HTML fallback (works even with the
    # interaction script disabled) and the actual data source _INTERACTION_
    # SCRIPT reads for the press-and-hold explanation bubble it shows
    # instead -- matching this report's "press to reveal info" convention
    # everywhere else, rather than relying on a real, dwell-timed hover the
    # rest of the report doesn't use. The extra class (not just an attribute
    # selector on `title`) is what the cursor:help styling hooks into, since
    # the script removes the title attribute itself once read, to stop a
    # native tooltip from also popping up and fighting the custom one.
    if title:
        class_attr = " header-config-pill--has-info"
        title_attr = f' title="{html.escape(title, quote=True)}"'
    else:
        class_attr = ""
        title_attr = ""
    return (
        f'<span class="header-config-pill{class_attr}"{title_attr}>'
        f'<span class="header-config-pill-key">{label}</span> {value}</span>'
    )


def _strategy_config_row_html(
    strategy: Strategy, contribution_amount: float | None = None, contribution_frequency: str | None = None,
) -> str:
    # Mostly summarizes whatever's set on the ENGINE-level Strategy fields
    # (stop loss, trailing stop, re-entry policy) -- generic to any Strategy
    # subclass, unlike its own strategy-specific params (e.g. buy/sell
    # threshold percents), which already live in the Configuration table and
    # don't need repeating here. SMA window is the one deliberate exception:
    # it's THE defining parameter of SMAThresholdStrategy specifically (every
    # other rule is relative to it), important enough to surface right next
    # to the risk controls rather than only in that table. Only ever shows a
    # pill for whatever's actually present -- no stop-loss configured means
    # no pill, not an empty/greyed placeholder.
    pills = []
    if contribution_amount:
        pills.append(_config_pill_html("Contribution", f"${contribution_amount:,.0f}/{contribution_frequency}"))
    if isinstance(strategy, SMAThresholdStrategy):
        pills.append(_config_pill_html("SMA", str(strategy.window)))
    if isinstance(strategy, IndicatorThresholdStrategy):
        # One pill per side, each summarizing every ACTIVE condition on that
        # side joined by its own AND/OR combine mode -- always reflects
        # whatever buy_conditions/sell_conditions the config actually says
        # (minus anything disabled), the same way the RSI reference lines
        # do. A disabled requirement is skipped entirely, not shown greyed
        # out -- same "no pill for what's not there" philosophy as the
        # module comment above.
        active_buy = [r for r in strategy.buy_requirements if r.is_active]
        if active_buy:
            joiner = " AND " if strategy.buy_combine == "all" else " OR "
            pills.append(_config_pill_html("Buy", joiner.join(r.describe_config() for r in active_buy)))
        active_sell = [r for r in strategy.sell_requirements if r.is_active]
        if active_sell:
            joiner = " AND " if strategy.sell_combine == "all" else " OR "
            pills.append(_config_pill_html("Sell", joiner.join(r.describe_config() for r in active_sell)))

    # Entry Stop-Loss / Trailing / Re-entry are all risk-control pills that
    # only mean anything in relation to each other (Re-entry, in particular,
    # only ever gates re-entry AFTER one of the other two fires) -- grouped
    # inside one soft-bordered cluster (see .header-stop-group CSS) so
    # that's visible at a glance, rather than reading as more of the same
    # flat pill row as SMA (a plain strategy parameter, unrelated to risk
    # control).
    stop_pills = []
    if strategy.entry_stop is not None:
        # "Entry" (not "Initial") -- one consistent label regardless of
        # whether a trailing stop is also configured, since it's always the
        # same thing either way: a fixed stop set once, at the buy
        # (possibly later raised by early_profit_guard), unlike "Trailing"
        # next to it which continuously ratchets. Not called "Entry
        # Stop-Loss" -- once early_profit_guard raises it above entry,
        # hitting it locks in a gain, not a loss (see EntryStop's own
        # docstring). percent is already signed (negative), so no negation
        # needed here, unlike hover_entry's positive-magnitude
        # initial_risk_percent below.
        guard = strategy.entry_stop.early_profit_guard
        guard_suffix = (
            f" (guard: +{guard.stop_above_entry_percent:.1f}% once +{guard.min_gain_percent:.1f}%)"
            if guard is not None
            else ""
        )
        stop_pills.append(_config_pill_html("Entry Stop", f"{strategy.entry_stop.percent:.1f}%{guard_suffix}"))
    if strategy.trailing_stop is not None:
        stop_pills.append(_config_pill_html(
            "Trailing",
            _trailing_stop_summary(strategy.trailing_stop),
            title=_trailing_stop_explanation(strategy.trailing_stop),
        ))
    if strategy.reentry_policy is not None:
        reentry_summary = _reentry_policy_summary(strategy.reentry_policy)
        if reentry_summary is not None:
            stop_pills.append(_config_pill_html(
                "Re-entry", reentry_summary, title=_reentry_policy_explanation(strategy.reentry_policy),
            ))

    if not pills and not stop_pills:
        return ""
    group_html = f'<div class="header-stop-group">{"".join(stop_pills)}</div>' if stop_pills else ""
    return f'<div class="header-config-row">{"".join(pills)}{group_html}</div>'


def _sparkline_svg(series: pd.Series, color: str, n_points: int = 48,
                    width: int = 180, height: int = 44, pad: float = 3.0) -> str:
    """Small inline equity-curve trace for the header's headline stat -- real
    data (downsampled to n_points), not decorative: same "give sparklines the
    same care as type" treatment as the rest of the report's charts, just at
    a much smaller scale (no axes/gridlines needed here)."""
    if len(series) < 2:
        return ""
    n_points = min(n_points, len(series))
    idx = [round(i * (len(series) - 1) / (n_points - 1)) for i in range(n_points)]
    vals = [float(series.iloc[i]) for i in idx]
    vmin, vmax = min(vals), max(vals)
    span = (vmax - vmin) or 1.0
    points = []
    for i, v in enumerate(vals):
        x = i / (n_points - 1) * width
        y = pad + (1 - (v - vmin) / span) * (height - 2 * pad)
        points.append(f"{x:.1f},{y:.1f}")
    last_x, last_y = points[-1].split(",")
    return (
        f'<svg class="header-sparkline" width="70" height="20" viewBox="0 0 {width} {height}" '
        'preserveAspectRatio="none">'
        f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.4" '
        'stroke-linecap="round" stroke-linejoin="round" />'
        f'<circle cx="{last_x}" cy="{last_y}" r="3.4" fill="{color}" />'
        "</svg>"
    )


_PART_SPAN_CLASSES = {
    "indicator": "qc-allocation-indicator",
    "symbol": "qc-allocation-symbol",
    "default": "qc-allocation-default-badge",
}


def _condition_parts_html(parts: list[tuple[str, str]]) -> str:
    # `parts` is (text, kind) pairs from TacticalAllocationStrategy's own
    # condition_parts()/pick_parts() (see tactical_allocation.py) -- kind
    # picks the span class below, "text" (or anything unrecognized) renders
    # plain. Built from typed parts rather than one preformatted string
    # specifically so ticker symbols and indicator names never need
    # regex-guessing apart here -- the strategy layer already knows which
    # is which.
    out = []
    for text, kind in parts:
        escaped = html.escape(text)
        cls = _PART_SPAN_CLASSES.get(kind)
        out.append(f'<span class="{cls}">{escaped}</span>' if cls else escaped)
    return "".join(out)


def _allocation_table_row_html(
    number: int | None, name: str, condition_parts: list[tuple[str, str]], pick_parts: list[tuple[str, str]],
) -> str:
    number_text = str(number) if number is not None else "&#8211;"
    pick_html = f'<span class="qc-allocation-arrow">&rarr;</span>{_condition_parts_html(pick_parts)}' if pick_parts else ""
    return (
        "<tr>"
        f'<td class="qc-allocation-num">{number_text}</td>'
        f'<td class="qc-allocation-name">{html.escape(name)}</td>'
        f"<td>{_condition_parts_html(condition_parts)}</td>"
        f'<td class="qc-allocation-pick">{pick_html}</td>'
        "</tr>"
    )


def _allocation_pipeline_html(strategy: TacticalAllocationStrategy) -> str:
    """A compact rule table -- one row per TacticalAllocationStrategy
    state, top to bottom in the SAME order the strategy itself evaluates
    them in every single bar (first match wins, see that class's own
    docstring). A plain table, not a left-to-right chain of connected
    boxes: a horizontal "A -> B -> C" layout reads as a journey through
    TIME (as if the strategy moves from state to state and could move
    back), which is flatly wrong -- there's no "current state" carried
    between bars at all, every bar re-evaluates this exact list from the
    top again. The caption below says so explicitly since a table's own
    row order doesn't make that on its own.

    Built entirely from the strategy's own parsed _states (via
    condition_parts()/pick_parts(), see tactical_allocation.py) -- never
    hand-typed -- so it can never drift out of sync with what the config
    actually does. Exactly one row gets an explicit "DEFAULT" tag: either
    the last configured state, if it has no `when` at all (an unconditional
    catch-all), or an appended "cash" row if even the last configured state
    can still fail to match -- there is ALWAYS exactly one true default,
    this makes it impossible to miss."""
    rows = [
        _allocation_table_row_html(i, s.name, s.condition_parts(), s.pick_parts())
        for i, s in enumerate(strategy._states, start=1)
    ]
    if not strategy._states[-1].is_fallback:
        rows.append(
            _allocation_table_row_html(
                None, "cash", [("DEFAULT", "default"), (" -- no earlier row matched", "text")], [],
            )
        )
    caption = (
        '<div class="qc-allocation-caption">Evaluated fresh every bar, top to bottom -- the FIRST matching '
        "row wins. This is a priority checklist, not a sequence over time: nothing here is a "
        "&#8220;current state&#8221; carried from the previous bar.</div>"
    )
    table = (
        '<table class="qc-allocation-table"><thead><tr>'
        '<th></th><th>State</th><th>Condition</th><th>Then</th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )
    return f'<div class="qc-allocation-pipeline">{table}{caption}</div>'


def _header_card_html(r: BacktestResult) -> str:
    # The logo sits outside the card (see .header-wrap/.header-logo CSS) --
    # a masthead-style wordmark above the report, not tucked inside its
    # own content -- so it's a sibling of, not a child of, this card div.
    # CSS var references, not real hex -- this is hand-written HTML/SVG (not
    # a Plotly figure), built once and shared by both themes, so it should
    # just always resolve against whichever theme is CURRENTLY active on the
    # page rather than being pinned to whichever theme happened to be
    # current when to_html() ran.
    metrics = r.strategy_metrics
    return_color = "var(--status-good)" if metrics.total_return >= 0 else "var(--status-critical)"
    cagr_text = "N/A" if math.isnan(metrics.cagr) else f"{metrics.cagr:+.1%}"
    sharpe_text = "N/A" if math.isnan(metrics.sharpe) else f"{metrics.sharpe:.2f}"
    pills = "".join(_symbol_pill_html(s) for s in r.symbols)

    # Same-universe Buy & Hold ("hold every traded symbol equally") is a
    # meaningful comparison for a strategy that trades ONE (or a small,
    # genuinely co-held) symbol -- it's the classic "was the active timing
    # worth it" question. It stops being meaningful once the strategy only
    # ever holds a SUBSET of a larger candidate list at a time (a rotation
    # strategy, e.g. TacticalAllocationStrategy's 10-symbol candidate pool,
    # or ComposerHolyGrailStrategy's 6) -- "buy and hold TECL+SOXL+SPXL+
    # LABU+UVXY+QQQ+KMLM+SVIX+SQQQ+TLT all at once forever" isn't a
    # portfolio anyone would actually hold (several of those decay to
    # ~zero if just held), so it's a misleading headline number. For any
    # multi-symbol result, prefer the first EXTERNAL passive benchmark the
    # config actually asked for (e.g. SPY) instead -- "did this beat the
    # market" is the comparison that's actually meaningful there. Single-
    # symbol results keep the original same-universe behavior unchanged.
    same_universe_bench = next((b for b in r.benchmarks if b.is_same_universe), None)
    external_bench = next(
        (b for b in r.benchmarks if not b.is_same_universe and b.mode == "buy-and-hold"), None
    )
    primary_bench = external_bench if (len(r.symbols) > 1 and external_bench is not None) else same_universe_bench

    if primary_bench is not None:
        beat_benchmark = metrics.total_return >= primary_bench.metrics.total_return
        vs_arrow = "▲" if beat_benchmark else "▼"
        vs_color = "var(--status-good)" if beat_benchmark else "var(--status-serious)"
        vs_wash = "var(--status-good-wash)" if beat_benchmark else "var(--status-serious-wash)"
        # same_universe_bench keeps the original unlabeled "vs Buy & Hold"
        # wording (unambiguous -- it's always the traded symbols
        # themselves); an external benchmark names what it actually is
        # (label is "<symbols>: Buy & Hold", e.g. "SPY: Buy & Hold") since
        # "vs Buy & Hold" alone would no longer say WHAT was held.
        vs_label = "Buy &amp; Hold" if primary_bench is same_universe_bench else html.escape(primary_bench.label.split(":")[0])
        # Same "no pill/chip for what's not configured" convention as every
        # other optional header element (see e.g. the Entry Stop pill) --
        # no chip at all, not an empty/greyed placeholder, when no suitable
        # benchmark was requested for this run.
        vs_chip_html = (
            f'<span class="header-vs-chip" style="color:{vs_color};background:{vs_wash}">'
            f"{vs_arrow} vs {vs_label} {primary_bench.metrics.total_return:+.1%}</span>"
        )
    else:
        vs_chip_html = ""

    # "What would the headline number read without the periodic deposits" --
    # same comparison as the "Strategy (No Contribution)" line already added
    # to the equity chart/stats table (see BacktestEngine.run), just
    # surfaced right under the big percent too, since that's the number a
    # reader's eye actually lands on first. Absent (no extra line, not a
    # placeholder) when contributions aren't configured, same "no chip for
    # what's not there" convention as vs_chip_html above.
    no_contribution_bench = next((b for b in r.benchmarks if b.mode == "no-contribution"), None)
    no_contribution_html = (
        f'<div class="header-perf-no-contrib">{no_contribution_bench.metrics.total_return:+.1%} '
        "without contribution</div>"
        if no_contribution_bench is not None
        else ""
    )

    return (
        '<div class="header-wrap">'
        f'<img class="header-logo" src="{_LOGO_DATA_URI}" alt="PraxFolio" />'
        '<div class="card header-card">'
        '<div class="header-row">'
        '<div class="header-identity">'
        '<div class="header-kicker">Backtest Report</div>'
        '<div class="header-headline-line">'
        f'<span class="header-headline">{_format_strategy_headline(r.strategy_name)}</span>'
        f"{pills}"
        "</div>"
        f'<div class="header-meta">{r.start:%b %d, %Y} – {r.end:%b %d, %Y} '
        f'({_format_duration(r.start, r.end)}) '
        f'&nbsp;·&nbsp; {r.resolution.display_name} bars</div>'
        f"{_strategy_config_row_html(r.strategy, r.contribution_amount, r.contribution_frequency)}"
        "</div>"
        '<div class="header-divider"></div>'
        '<div class="header-performance">'
        '<div class="header-perf-label">Total Return</div>'
        '<div class="header-perf-main">'
        f"{_sparkline_svg(r.strategy_equity, return_color)}"
        f'<span class="header-perf-value" style="color:{return_color}">{metrics.total_return:+.1%}</span>'
        "</div>"
        f"{no_contribution_html}"
        f'<div class="header-perf-secondary"><b>{cagr_text}</b> CAGR '
        f'&nbsp;·&nbsp; Sharpe <b>{sharpe_text}</b></div>'
        f"{vs_chip_html}"
        "</div>"
        "</div>"
        f'<div class="header-generated-tag">Generated {r.generated_at:%b %d, %Y %H:%M}</div>'
        "</div>"
        "</div>"
    )


def _layout_kwargs(theme: Theme, **overrides) -> dict:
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
        font=dict(family=FONT_FAMILY, size=13, color=theme.ink_primary),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=theme.surface,
        margin=dict(l=56, r=24, t=8, b=36),
        height=408,  # +20% over the original 340px
        showlegend=False,
        hovermode="x",
        dragmode=False,
    )
    base.update(overrides)
    return base


def _style_axes(fig: go.Figure, theme: Theme, x_fixedrange: bool = True, y_fixedrange: bool = True) -> None:
    # No native Plotly spikes here -- the crosshair is fully custom (see
    # _INTERACTION_SCRIPT) so it can stay live while the mouse button is held,
    # which Plotly's own hover/spike pipeline does not (it goes quiet during
    # a mousedown drag, discovered while building the press-and-hold tooltip).
    # x_fixedrange/y_fixedrange=False is only for the Price chart, which needs
    # real axis zoom/pan (see _price_figure) -- both stay fixed elsewhere.
    fig.update_xaxes(fixedrange=x_fixedrange, showgrid=False, linecolor=theme.axis_line,
                      tickfont=dict(family=FONT_FAMILY, color=theme.ink_muted, size=11))
    fig.update_yaxes(fixedrange=y_fixedrange, gridcolor=theme.gridline, zerolinecolor=theme.axis_line,
                      tickfont=dict(family=FONT_FAMILY, color=theme.ink_muted, size=11),
                      title_font=dict(family=FONT_FAMILY, color=theme.ink_secondary, size=12))


def _strategy_label(r: BacktestResult) -> str:
    # ':' between the symbol list and the strategy name specifically so a
    # multi-symbol list ("QQQ, AAPL, MSFT") doesn't read as one more
    # comma-joined item alongside the strategy name. Past 3 symbols (e.g. a
    # tactical-allocation strategy rotating across a dozen tickers) that
    # prefix dwarfs the strategy name itself and makes the legend/table
    # header unreadably long, so it's dropped entirely -- the full symbol
    # list is still shown elsewhere (Configuration table, page header).
    if len(r.symbols) > 3:
        return f"'{r.strategy_name}' Strategy"
    return f"{', '.join(r.symbols)}: '{r.strategy_name}' Strategy"


# Strips the redundant SMA-value/close-price restatement from a strategy's
# entry/exit reason for tooltip display only -- those exact numbers are
# already shown in the OHLC/indicator rows just above in the same tooltip
# (for whichever date is actually hovered), so repeating them in the reason
# line below reads as cluttered/duplicated. Trade.entry_explanation/
# exit_explanation themselves keep the full numeric detail unchanged, for
# anything other than this tooltip (e.g. a future CSV export).
_SMA_VALUE_RE = re.compile(r"(SMA\(\d+\))=[\d.]+")
_CLOSE_PAREN_RE = re.compile(r"\s*\(close=[\d.]+\)")


def _trim_explanation(explanation: str) -> str:
    return _CLOSE_PAREN_RE.sub("", _SMA_VALUE_RE.sub(r"\1", explanation))


def _equity_holdings_customdata(
    equity: pd.Series, trades: list[Trade], price_by_symbol: dict[str, pd.Series]
) -> list[dict]:
    """Per-date 'what's currently held, and its unrealized P&L' -- one entry
    per bar in `equity` (aligned 1:1, in order), smuggled onto the Strategy
    line's own `customdata` (see _equity_figure) so the readout bar's line 2
    has something to fall back to on a bar with no buy/sell of its own (see
    renderLinesReadout): still says something real ('Holding TQQQ +5.2%'),
    not just 'nothing happened here.' Deliberately excludes the entry/exit
    dates themselves -- those days already get their own Bought/Sold line
    from the Action marker, so a position's holding range only covers the
    days strictly BETWEEN entry and exit (or through the last bar, for a
    trade still open at report end)."""
    holdings_by_date: dict[pd.Timestamp, list[dict]] = {date: [] for date in equity.index}
    for t in trades:
        price_series = price_by_symbol.get(t.symbol)
        if price_series is None:
            continue
        mask = (
            equity.index > t.entry_date
            if t.exit_date is None
            else (equity.index > t.entry_date) & (equity.index < t.exit_date)
        )
        for date in equity.index[mask]:
            if date not in price_series.index:
                continue
            current_price = price_series.loc[date]
            holdings_by_date[date].append({
                "symbol": t.symbol,
                "unrealizedPercent": (current_price - t.entry_price) / t.entry_price * 100,
                "unrealizedDollar": (current_price - t.entry_price) * t.shares,
            })
    return [{"holdings": holdings_by_date[date]} for date in equity.index]


def _equity_hover_event(date: pd.Timestamp, sells: list[Trade], buys: list[Trade],
                         equity_value: float) -> str:
    """One combined tooltip for everything that happened on this date, across
    every symbol -- a rotation (sell old, buy new, same day) reads as ONE
    marker/hover with both halves of the story, not two separate markers a
    reader has to hold in their head at once. Sells first (the 'why room was
    freed up'), then buys (the 'what took its place'), then the resulting
    equity level -- narrative order, not alphabetical or trade-id order."""
    header = f'<div class="qc-tooltip-trade-header">{date:%b %d, %Y}</div>'
    lines = []
    for t in sells:
        color = "var(--status-good)" if t.return_percent >= 0 else "var(--status-critical)"
        sign = "+" if t.pnl >= 0 else "-"
        lines.append(
            f'<b>Sold {t.symbol}</b> &middot; {t.raw_shares:,.2f} shares @ ${t.raw_exit_price:.2f}<br>'
            f'<b style="color:{color}">{t.return_percent:+.1f}%</b> &nbsp; '
            f'<b style="color:{color}">{sign}${abs(t.pnl):,.2f}</b><br>'
            f'<span class="qc-tooltip-wrap">{_trim_explanation(t.exit_explanation)}</span>'
        )
    for t in buys:
        lines.append(
            f'<b>Bought {t.symbol}</b> &middot; {t.raw_shares:,.2f} shares @ ${t.raw_entry_price:.2f}<br>'
            f'<span class="qc-tooltip-wrap">{_trim_explanation(t.entry_explanation)}</span>'
        )
    lines.append(f'<b>Equity</b> ${equity_value:,.2f}')
    return header + "<br>".join(lines)


def _add_equity_action_markers(fig: go.Figure, trades: list[Trade], equity: pd.Series,
                                theme: Theme) -> list[tuple[str, str, str]]:
    """One circle per DATE that had any action (entry and/or exit, across
    every symbol) on the blended Equity curve -- not one marker per trade
    leg, so a same-day rotation (sell old symbol, buy new one) shows as a
    single marker carrying both halves of the story (see
    _equity_hover_event) instead of two overlapping arrows a reader has to
    piece together themselves. Positioned at that date's actual equity
    value, since there's no per-symbol price axis here to place it against.
    Colored by what kind of day it was: pure buy, pure sell, or a same-day
    rotation of both -- the specific symbols/prices/reasons are all in the
    hover text, not encoded in color (which would need one color per symbol
    across a potentially wide traded universe)."""
    if not trades:
        return []
    events: dict[pd.Timestamp, dict[str, list[Trade]]] = {}
    for t in trades:
        events.setdefault(t.entry_date, {"buys": [], "sells": []})["buys"].append(t)
        if t.exit_date is not None:
            events.setdefault(t.exit_date, {"buys": [], "sells": []})["sells"].append(t)

    # The entry->exit span of one trade, as positions into the EQUITY index
    # (not dates) plus the equity value at each end -- everything
    # _INTERACTION_SCRIPT needs to draw this trade's press-and-hold connector
    # on this curve (see markerTradeLink). Positions, not timestamps, for the
    # same reason the Price chart's meta.trades uses them: no date
    # representation has to agree between Python and Plotly's serializer.
    # None for a still-open trade -- there's no exit point to connect to yet.
    def link(t: Trade) -> dict | None:
        if t.exit_date is None or t.entry_date not in equity.index or t.exit_date not in equity.index:
            return None
        return {
            "startIdx": int(equity.index.get_loc(t.entry_date)),
            "endIdx": int(equity.index.get_loc(t.exit_date)),
            "y0": float(equity.loc[t.entry_date]),
            "y1": float(equity.loc[t.exit_date]),
            # The POSITION's own return, the same number the Price chart's
            # connector and this trade's own hover text show -- deliberately
            # not the equity curve's change between those two dates, which is
            # a different quantity (it also carries every other holding, plus
            # position sizing) and would quietly contradict them.
            "returnPercent": t.return_percent,
            # Named here (unlike the Price chart's, which passes null) --
            # this curve blends every symbol, so which position a percentage
            # belongs to isn't otherwise anywhere on screen.
            "symbol": t.symbol,
        }

    rotation_color = theme.status_serious
    xs, ys, colors, hovertext, customdata = [], [], [], [], []
    has_buy_only = has_sell_only = has_rotation = False
    for date in sorted(events):
        buys, sells = events[date]["buys"], events[date]["sells"]
        if buys and sells:
            color, has_rotation = rotation_color, True
        elif buys:
            color, has_buy_only = theme.buy_color, True
        else:
            color, has_sell_only = theme.sell_color, True
        value = equity.loc[date]
        xs.append(date)
        ys.append(value)
        colors.append(color)
        hovertext.append(_equity_hover_event(date, sells, buys, value))
        # Raw fields (not the pre-rendered hovertext string above) -- the
        # readout bar (see computeLinesReadout/renderLinesReadout in
        # _INTERACTION_SCRIPT) reads this directly to build its OWN compact
        # one-line summary, the same "don't scrape it back out of hovertext
        # markup" split the Price chart's readout already uses against
        # hover_entry/hover_exit (see meta.trades in _price_figure).
        customdata.append({
            "sells": [
                {"symbol": t.symbol, "shares": t.raw_shares, "price": t.raw_exit_price,
                 "returnPercent": t.return_percent, "pnl": t.pnl,
                 "reason": _trim_explanation(t.exit_explanation), "link": link(t)}
                for t in sells
            ],
            "buys": [
                {"symbol": t.symbol, "shares": t.raw_shares, "price": t.raw_entry_price,
                 "reason": _trim_explanation(t.entry_explanation), "link": link(t)}
                for t in buys
            ],
        })

    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers", name="Action",
        marker=dict(symbol="circle", size=9, color=colors, line=dict(width=1, color=theme.surface)),
        hovertext=hovertext, hoverinfo="none", customdata=customdata,
    ))
    legend_items: list[tuple[str, str, str]] = []
    if has_buy_only:
        legend_items.append(("Buy", theme.buy_color, "circle"))
    if has_sell_only:
        legend_items.append(("Sell", theme.sell_color, "circle"))
    if has_rotation:
        legend_items.append(("Rotation", rotation_color, "circle"))
    return legend_items


_EQUITY_CANDLE_PERIODS: list[tuple[str, str]] = [
    ("D", "daily"), ("W", "weekly"), ("M", "monthly"), ("Y", "yearly"),
]


def _equity_period_candles(
    equity: pd.Series, trades: list[Trade], spy_equity: pd.Series | None, period: str,
    contributions: pd.Series | None = None, spy_contributions: pd.Series | None = None,
) -> tuple[list, list, list, list, list, list[dict]]:
    """One OHLC bucket of the Equity curve per calendar day/week/month/year
    (`period` is one of "D"/"W"/"M"/"Y") -- real open/high/low/close of the
    curve's own daily values for W/M/Y (open = that bucket's first daily
    value, close = its last, high/low = the daily max/min in between), not
    a decorative or normalized height. "D" is a special case: there's only
    ONE daily equity value per day (no intraday data at all), so a day
    candle can't have a real wick -- open is simply the PRIOR day's close,
    and high/low collapse to whichever of open/close is bigger/smaller. An
    honest reflection of what the data actually has, not a bug -- Week/
    Month/Year candles above it in granularity get real wicks.

    Each bucket's own entry in the returned `customdata` list is the
    period-summary the readout bar shows on hover in Candles view (see
    computeCandlesReadout/renderCandlesReadout in _INTERACTION_SCRIPT):
    that bucket's own return (%, $), the SPY benchmark's return over the
    IDENTICAL window (None if no SPY benchmark is configured), and how the
    trades that CLOSED during the bucket did (count, win/loss split,
    best/worst by return%).

    contributions/spy_contributions (both None by default, meaning no
    contribution schedule was configured): a candle's raw open-to-close
    dollar move is left untouched -- literally what the account balance
    did, deposits included, same "raw equity is real, only DERIVED stats
    get contribution-adjusted" choice compute_metrics makes for
    max_drawdown. But `returnPercent`/`returnDollar`/`benchmarkPercent`
    below have that bucket's own total contribution (contributions.loc
    [start:end].sum()) subtracted back out first -- otherwise a bucket a
    deposit landed in would read the deposit itself as investment
    performance, exactly the same distortion compute_metrics's own
    docstring describes for a raw equity.pct_change(), just accumulated
    over a whole candle's window instead of one bar. spy_contributions
    does the identical netting for the benchmark side, since a Buy & Hold
    benchmark configured with the same contribution schedule (see
    BuyAndHoldStrategy) has the exact same bars-with-deposits problem in
    its OWN equity curve."""
    spy = spy_equity.reindex(equity.index) if spy_equity is not None else None

    if period == "D":
        dates = list(equity.index)
        opens_s = equity.shift(1)
        opens_s.iloc[0] = equity.iloc[0]
        opens, closes = opens_s.tolist(), equity.tolist()
        highs = [max(o, c) for o, c in zip(opens, closes)]
        lows = [min(o, c) for o, c in zip(opens, closes)]
        starts, ends = dates, dates
        if spy is not None:
            spy_opens_s = spy.shift(1)
            spy_opens_s.iloc[0] = spy.iloc[0]
            spy_open_by_end = dict(zip(dates, spy_opens_s.tolist()))
            spy_close_by_end = dict(zip(dates, spy.tolist()))
        else:
            spy_open_by_end = spy_close_by_end = {}
    else:
        # A calendar bucket is unambiguous regardless of timezone (a
        # UTC-midnight daily bar's own week/month/year never shifts) --
        # tz_localize(None) here just silences pandas' to_period() tz-drop
        # warning, it doesn't change which bucket any bar lands in.
        period_key = equity.index.tz_localize(None).to_period(period)
        grouped = list(equity.groupby(period_key))
        dates = [g.index[-1] for _, g in grouped]
        starts = [g.index[0] for _, g in grouped]
        ends = [g.index[-1] for _, g in grouped]
        opens = [g.iloc[0] for _, g in grouped]
        highs = [g.max() for _, g in grouped]
        lows = [g.min() for _, g in grouped]
        closes = [g.iloc[-1] for _, g in grouped]
        if spy is not None:
            # Grouped with the SAME period_key (computed from `equity`'s own
            # index) so SPY's buckets land on exactly the same boundaries as
            # the strategy's, whatever SPY's own quiet days happen to be.
            # dict(list(...)), not dict(...) directly -- pandas' GroupBy
            # object triggers dict()'s mapping-protocol path rather than its
            # pairs-iterable path when passed to it bare (confirmed: raises
            # "'PeriodIndex' object is not callable" on this pandas
            # version), so it has to be forced through plain iteration first.
            spy_grouped = dict(list(spy.groupby(period_key)))
            spy_open_by_end = {end: spy_grouped[key].iloc[0] for end, (key, _) in zip(ends, grouped)}
            spy_close_by_end = {end: spy_grouped[key].iloc[-1] for end, (key, _) in zip(ends, grouped)}
        else:
            spy_open_by_end = spy_close_by_end = {}

    customdata = []
    for start, end, o, c in zip(starts, ends, opens, closes):
        period_trades = [t for t in trades if t.exit_date is not None and start <= t.exit_date <= end]
        wins = [t for t in period_trades if t.return_percent >= 0]
        losses = [t for t in period_trades if t.return_percent < 0]
        best = max(period_trades, key=lambda t: t.return_percent, default=None)
        worst = min(period_trades, key=lambda t: t.return_percent, default=None)
        period_contribution = contributions.loc[start:end].sum() if contributions is not None else 0.0
        benchmark_percent = None
        b_open, b_close = spy_open_by_end.get(end), spy_close_by_end.get(end)
        if pd.notna(b_open) and pd.notna(b_close) and b_open:
            period_spy_contribution = (
                spy_contributions.loc[start:end].sum() if spy_contributions is not None else 0.0
            )
            benchmark_percent = (b_close - b_open - period_spy_contribution) / b_open * 100
        customdata.append({
            "returnPercent": (c - o - period_contribution) / o * 100,
            "returnDollar": c - o - period_contribution,
            "benchmarkPercent": benchmark_percent,
            "tradeCount": len(period_trades),
            "wins": len(wins),
            "losses": len(losses),
            "best": {"symbol": best.symbol, "returnPercent": best.return_percent} if best else None,
            "worst": {"symbol": worst.symbol, "returnPercent": worst.return_percent} if worst else None,
        })
    return dates, opens, highs, lows, closes, customdata


def _add_equity_candles(
    fig: go.Figure, equity: pd.Series, trades: list[Trade], spy_equity: pd.Series | None, theme: Theme,
    contributions: pd.Series | None = None, spy_contributions: pd.Series | None = None,
) -> None:
    """Adds all four Day/Week/Month/Year candlestick traces (see
    _equity_period_candles), every one hidden by default -- the Candles
    view's period selector (_EQUITY_PERIOD_TOGGLE_HTML, wired in
    _INTERACTION_SCRIPT) flips exactly one visible at a time, and the
    Lines/Candles toggle hides all four together when Lines is selected.
    Building all four up front (rather than recomputing on period-switch)
    keeps every switch a plain Plotly.restyle visibility flip, same as
    every other toggle on this page -- no server round-trip, no re-render.
    No hovertext of its own (hoverinfo="none") -- the readout bar (not the
    floating bubble) is what shows the period summary, reading each
    trace's own `customdata` directly (see computeCandlesReadout)."""
    if len(equity) < 1:
        return
    for period, label in _EQUITY_CANDLE_PERIODS:
        dates, opens, highs, lows, closes, customdata = _equity_period_candles(
            equity, trades, spy_equity, period, contributions, spy_contributions,
        )
        fig.add_trace(go.Candlestick(
            x=dates, open=opens, high=highs, low=lows, close=closes, customdata=customdata,
            name=f"Equity ({label})", visible=False, hoverinfo="none",
            increasing=dict(line=dict(color=theme.status_good), fillcolor=theme.status_good),
            decreasing=dict(line=dict(color=theme.status_critical), fillcolor=theme.status_critical),
        ))


def _trade_summary(t: Trade | None) -> str:
    if t is None:
        return "N/A"
    exit_label = f"{t.exit_date:%Y-%m-%d}" if t.exit_date is not None else "(open)"
    return f"{t.symbol} {t.return_percent:+.1f}% (${t.pnl:,.0f}), {t.entry_date:%Y-%m-%d}→{exit_label}"


def _entry_stop_price(t: Trade) -> float:
    # t.initial_risk_percent is a snapshot of abs(strategy.entry_stop.percent)
    # at entry time (see walk.py) -- the ORIGINAL fixed floor, before any
    # early_profit_guard might later raise it above entry. Applied to
    # raw_entry_price (not entry_price) since this feeds the stop-line drawn
    # against the price panel's own raw-scale candlestick/line -- exact, not
    # an approximation, for the same reason BarSeries.to_raw's per-bar
    # conversion is exact at entry_date specifically.
    return t.raw_entry_price * (1 - t.initial_risk_percent / 100)


def _add_trade_markers(
    fig: go.Figure, trades: list[Trade], ohlc, theme: Theme
) -> list[tuple[str, str, str]]:
    """Adds buy/sell marker traces to `fig` and returns the (label, color, kind)
    legend entries for whichever marker types actually occurred."""
    # (position, trade) pairs, not bare trades -- each marker trace ships its
    # points' positions into `trades` as its own meta.tradeIdx, which is how
    # _INTERACTION_SCRIPT gets from "the marker under the cursor" to that
    # trade's entry/exit window in the figure-level meta.trades list (see
    # markerTradeLink) without matching on dates.
    buys = list(enumerate(trades))
    signal_exits = [(i, t) for i, t in enumerate(trades) if t.exit_reason == "signal"]
    stop_loss_exits = [(i, t) for i, t in enumerate(trades) if t.exit_reason == "stop_loss"]
    trailing_stop_exits = [(i, t) for i, t in enumerate(trades) if t.exit_reason == "trailing_stop"]
    legend_items: list[tuple[str, str, str]] = []

    # Offset triangles below the candle's low (buy) / above its high (sell)
    # instead of sitting on the close price -- on the candles view that put
    # them right on top of (or inside) the candle body itself. Sized as a
    # percent of that bar's OWN low/high, not the symbol's overall price
    # range -- a long backtest can span a huge price range (e.g. $20 to
    # $600), and an offset sized off the whole range looked fine near the
    # high end but floated the markers far away from the candle wherever
    # price was much lower earlier in the same chart.
    MARKER_PAD_PERCENT = 0.004

    def hover_entry(t: Trade) -> str:
        header = f'<div class="qc-tooltip-trade-header">{t.symbol} &middot; {t.entry_date:%b %d, %Y}</div>'
        reason = f'<span class="qc-tooltip-wrap">{_trim_explanation(t.entry_explanation)}</span>'
        lines = [reason, f"{t.raw_shares:,.2f} shares @ ${t.raw_entry_price:.2f}"]
        if t.initial_risk_percent is not None:
            # initial_risk_percent is stored as a positive magnitude (the
            # ORIGINAL floor's distance from entry, e.g. 3.4) -- negated here
            # since the stop itself sits BELOW entry at this point (entry
            # time, before any early_profit_guard could have raised it), an
            # actual -3.4% move, not a +3.4% one. Same "Entry Stop" label as
            # the header pill (not "...Stop-Loss" -- see EntryStop's own
            # docstring), always, regardless of whether a trailing stop is
            # also configured (see that pill's own comment for why one
            # consistent term beats a conditional one).
            lines.append(f"Entry Stop {-t.initial_risk_percent:.1f}% = ${_entry_stop_price(t):.2f}")
        return header + "<br>".join(lines)

    def hover_exit(t: Trade) -> str:
        exit_date = f"{t.exit_date:%b %d, %Y}" if t.exit_date is not None else "(open)"
        header = f'<div class="qc-tooltip-trade-header">{t.symbol} &middot; {exit_date}</div>'
        lines = [f'<span class="qc-tooltip-wrap">{_trim_explanation(t.exit_explanation)}</span>']
        if t.return_percent is not None and t.pnl is not None:
            # A CSS var reference, not theme.status_good/critical -- this
            # HTML string ends up in the custom JS tooltip (a real DOM
            # element, not part of Plotly's own SVG rendering), so it can
            # just always resolve against whichever theme is CURRENTLY
            # active on the page, regardless of which theme pass generated
            # this particular trace.
            color = "var(--status-good)" if t.return_percent >= 0 else "var(--status-critical)"
            sign = "+" if t.pnl >= 0 else "-"
            lines.append(f'<b style="color:{color}">{t.return_percent:+.1f}%</b> &nbsp; '
                         f'<b style="color:{color}">{sign}${abs(t.pnl):,.2f}</b>')
        lines.append(f"{t.raw_shares:,.2f} shares @ ${t.raw_exit_price:.2f}")
        return header + "<br>".join(lines)

    marker_line = dict(width=1, color=theme.surface)
    if buys:
        fig.add_trace(go.Scatter(
            x=[t.entry_date for _, t in buys],
            y=[ohlc.loc[t.entry_date, "low"] * (1 - MARKER_PAD_PERCENT) for _, t in buys],
            mode="markers", name="Buy",
            marker=dict(symbol="arrow-up", color=theme.buy_color, size=11, line=marker_line),
            hovertext=[hover_entry(t) for _, t in buys], hoverinfo="none",
            meta={"tradeIdx": [i for i, _ in buys]},
            # Read by _INTERACTION_SCRIPT to draw the same press-and-hold
            # stop-price line/axis-badge already used for milestone-based
            # trailing stops (see "Milestone" trace below) -- NaN (not None;
            # customdata is a numeric array) for any trade with no fixed stop
            # configured, so pressing on that Buy marker simply shows no
            # stop line.
            customdata=[
                _entry_stop_price(t) if t.initial_risk_percent is not None else float("nan")
                for _, t in buys
            ],
        ))
        legend_items.append(("Buy", theme.buy_color, "arrow-up"))
    if signal_exits:
        fig.add_trace(go.Scatter(
            x=[t.exit_date for _, t in signal_exits],
            y=[ohlc.loc[t.exit_date, "high"] * (1 + MARKER_PAD_PERCENT) for _, t in signal_exits],
            mode="markers", name="Sell",
            marker=dict(symbol="arrow-down", color=theme.sell_color, size=11, line=marker_line),
            hovertext=[hover_exit(t) for _, t in signal_exits], hoverinfo="none",
            meta={"tradeIdx": [i for i, _ in signal_exits]},
        ))
        legend_items.append(("Sell", theme.sell_color, "arrow-down"))
    if stop_loss_exits:
        fig.add_trace(go.Scatter(
            x=[t.exit_date for _, t in stop_loss_exits],
            y=[ohlc.loc[t.exit_date, "high"] * (1 + MARKER_PAD_PERCENT) for _, t in stop_loss_exits],
            mode="markers", name="Sell (stop-loss)",
            marker=dict(symbol="x", color=theme.status_critical, size=9, line=marker_line),
            hovertext=[hover_exit(t) for _, t in stop_loss_exits], hoverinfo="none",
            meta={"tradeIdx": [i for i, _ in stop_loss_exits]},
        ))
        legend_items.append(("Sell (stop-loss)", theme.status_critical, "x"))
    if trailing_stop_exits:
        fig.add_trace(go.Scatter(
            x=[t.exit_date for _, t in trailing_stop_exits],
            y=[ohlc.loc[t.exit_date, "high"] * (1 + MARKER_PAD_PERCENT) for _, t in trailing_stop_exits],
            mode="markers", name="Sell (trailing stop)",
            marker=dict(symbol="diamond", color=theme.categorical[4], size=9, line=marker_line),
            hovertext=[hover_exit(t) for _, t in trailing_stop_exits], hoverinfo="none",
            meta={"tradeIdx": [i for i, _ in trailing_stop_exits]},
        ))
        legend_items.append(("Sell (trailing stop)", theme.categorical[4], "diamond"))

    # One row per (trade, milestone) -- a milestone-based trailing stop (see
    # TrailingStop.current_milestone) can log several of these across a
    # single trade's life, independent of whether/when the stop eventually
    # fires, so this doesn't just reuse trailing_stop_exits above.
    milestone_events = [
        (date, milestone, stop, raw_stop)
        for t in trades for (date, milestone, stop, raw_stop) in t.milestone_events
    ]
    if milestone_events:
        fig.add_trace(go.Scatter(
            x=[e[0] for e in milestone_events],
            y=[ohlc.loc[e[0], "high"] * (1 + MARKER_PAD_PERCENT) for e in milestone_events],
            mode="markers+text", name="Milestone",
            # The marker itself is fully transparent -- kept only so
            # _INTERACTION_SCRIPT's marker-trace detection (checks for
            # "markers" in trace.mode) and its marker.symbol lookup still
            # find this trace; the actual visual signal is just the bold
            # "i" text below, which reads much cleaner on the chart than a
            # solid filled circle. "circle-open" specifically (not plain
            # "circle") so its glyph-dict key stays free for a plain "circle"
            # marker to fall through to the tooltip's generic "●" default --
            # see the Equity chart's own Action marker (_add_equity_action_markers),
            # which wants exactly that plain dot, not this "i" glyph.
            marker=dict(symbol="circle-open", size=13, opacity=0),
            text=["<b>i</b>" for _ in milestone_events],
            textposition="middle center",
            textfont=dict(color=theme.categorical[4], size=13, family=FONT_FAMILY),
            hovertext=[
                f"Milestone {milestone} reached -- stop raised to ${raw_stop:.2f}"
                for _, milestone, stop, raw_stop in milestone_events
            ],
            hoverinfo="none",
            # Read directly by _INTERACTION_SCRIPT (not regex-parsed out of
            # hovertext) to draw the press-and-hold soft-red stop-price line
            # -- raw_stop (not stop) since it's drawn against the price
            # panel's own raw-scale candlestick/line.
            customdata=[raw_stop for _, _, _, raw_stop in milestone_events],
        ))
        legend_items.append(("Milestone", theme.categorical[4], "circle"))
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
