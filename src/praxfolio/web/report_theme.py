"""Adapt saved standalone reports to the current web theme without altering results.

Reports contain a bundled Plotly runtime and serialized light/dark figures. Only
presentation tokens outside that runtime are replaced; saved files are never written.
"""
from __future__ import annotations

import re

from praxfolio.charts.equity import DARK_THEME, LIGHT_THEME, _theme_css_block

# Frozen colors used by reports generated before the Graphite + Copper redesign.
_LEGACY_LIGHT = {
    'page_bg': '#f6f6f7', 'surface': '#ffffff', 'header_bg': '#eeeeef',
    'ink_primary': '#0b0b0b', 'ink_secondary': '#52514e', 'ink_muted': '#898781',
    'gridline': '#e5e5e6', 'axis_line': '#c7c7c9',
    'status_good': '#0ca30c', 'status_serious': '#ec835a', 'status_critical': '#d03b3b',
    'buy_color': '#00c853', 'sell_color': '#ff1744',
    'categorical': ['#2a78d6', '#1baf7a', '#eda100', '#008300', '#4a3aa7', '#e34948', '#e87ba4', '#eb6834'],
}
_LEGACY_DARK = {
    'page_bg': '#121214', 'surface': '#1c1d1f', 'header_bg': '#26272b',
    'ink_primary': '#f2f1ee', 'ink_secondary': '#b9b7b0', 'ink_muted': '#87857d',
    'gridline': '#2c2d30', 'axis_line': '#4a4b4e',
    'status_good': '#2fd12f', 'status_serious': '#f2a181', 'status_critical': '#e2585a',
    'buy_color': '#00e676', 'sell_color': '#ff5252',
    'categorical': ['#5b9bea', '#3ecf9a', '#f0b429', '#3ecf3e', '#8a7ae0', '#f16d6d', '#f5a0c0', '#f4936a'],
}

# Graphite + Copper reports generated before Terracotta & Walnut.
_GRAPHITE_LIGHT = {
    'page_bg': '#f2f5f5',
    'surface': '#ffffff',
    'header_bg': '#ffffff',
    'ink_primary': '#243238',
    'ink_secondary': '#43555e',
    'ink_muted': '#5e6d75',
    'gridline': '#dae2e4',
    'axis_line': '#b8c7cc',
    'status_good': '#397568',
    'status_serious': '#9a5638',
    'status_critical': '#b65358',
    'buy_color': '#21856b',
    'sell_color': '#bf415b',
    'categorical': ['#176e79', '#6269a8', '#9a5638', '#397568', '#8067a2', '#b65358', '#a45c83', '#92713e'],
}
_GRAPHITE_DARK = {
    'page_bg': '#151e22',
    'surface': '#202d32',
    'header_bg': '#202d32',
    'ink_primary': '#edf3f2',
    'ink_secondary': '#c3d1d4',
    'ink_muted': '#abbcc1',
    'gridline': '#36494f',
    'axis_line': '#536b73',
    'status_good': '#8db5a4',
    'status_serious': '#e0ab8d',
    'status_critical': '#f09b9d',
    'buy_color': '#78d3ad',
    'sell_color': '#ffa0b1',
    'categorical': ['#76c0c8', '#b1afe3', '#e0ab8d', '#8db5a4', '#bca5db', '#f09b9d', '#dfa2c3', '#d4bc8b'],
}

# Dark reports generated with the Walnut palette.
_WALNUT_DARK = {
    'page_bg': '#211c18',
    'surface': '#2c2520',
    'header_bg': '#2c2520',
    'ink_primary': '#efe2d2',
    'ink_secondary': '#d4c2ae',
    'ink_muted': '#bdaa9a',
    'gridline': '#55473d',
    'axis_line': '#7d6a5a',
    'status_good': '#a7bc98',
    'status_serious': '#d4b47d',
    'status_critical': '#d99a91',
    'buy_color': '#b6c7a1',
    'sell_color': '#e1a49b',
    'categorical': ['#d49a72', '#9eb3c6', '#d4b47d', '#a7bc98', '#bca8c4', '#d99a91', '#c899ab', '#bdb080'],
}

_HEX = re.compile(r'#[0-9a-fA-F]{6}\b')
_RGBA = re.compile(r'rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([\d.]+)\s*\)')


def _color_map() -> dict[str, str]:
    result = {}
    for legacy, current in (
        (_LEGACY_LIGHT, LIGHT_THEME), (_LEGACY_DARK, DARK_THEME),
        (_GRAPHITE_LIGHT, LIGHT_THEME), (_GRAPHITE_DARK, DARK_THEME),
        (_WALNUT_DARK, DARK_THEME),
    ):
        for key, value in legacy.items():
            if key == 'categorical':
                result.update(zip(value, current.categorical))
            else:
                result[value] = getattr(current, key)
    return result


def _restyle_fragment(fragment: str, colors: dict[str, str]) -> str:
    fragment = _HEX.sub(lambda m: colors.get(m[0].lower(), m[0]), fragment)

    def rgba(match: re.Match) -> str:
        old = '#{:02x}{:02x}{:02x}'.format(*[int(match[i]) for i in (1, 2, 3)])
        if old not in colors:
            return match[0]
        color = colors[old].lstrip('#')
        rgb = [int(color[i:i + 2], 16) for i in (0, 2, 4)]
        return f'rgba({rgb[0]},{rgb[1]},{rgb[2]},{match[4]})'

    fragment = _RGBA.sub(rgba, fragment)
    fragment = fragment.replace('system-ui, -apple-system, \'Segoe UI\', sans-serif', "'IBM Plex Sans', system-ui, sans-serif")
    return fragment.replace('var THEME_KEY = "qc-appearance";', 'var THEME_KEY = "praxfolio-theme";')


_REPORT_CSS = '''
body { padding:24px clamp(12px, 3vw, 48px) 64px; font-family:'IBM Plex Sans',system-ui,sans-serif; }
.card, .header-wrap { max-width:none; }
.card { border-radius:12px; box-shadow:none; border-color:var(--wash-2); }
.header-card { background:var(--surface); }
.header-logo { display:none; }
button, input, .qc-zoom-btn { font-family:'IBM Plex Sans',system-ui,sans-serif; }
.qc-appearance-toggle, .qc-settings-popover > .qc-settings-title:first-child { display:none; }
@media(max-width:620px) { body {padding:16px 10px 48px;} .card {padding:18px 14px; border-radius:10px;} }
'''
_THEME_SYNC = '''
<script>
(function () {
  function syncTheme(theme) {
    if (theme !== 'light' && theme !== 'dark') return;
    var control = document.querySelector('.qc-appearance-btn[data-appearance="' + theme + '"]');
    if (control) control.click();
    else document.documentElement.setAttribute('data-theme', theme);
  }
  window.addEventListener('storage', function (event) {
    if (event.key === 'praxfolio-theme') syncTheme(event.newValue);
  });
})();
</script>
'''


def themed_report_html(document: str) -> str:
    """Return a themed view of an existing report, preserving data and Plotly JS."""
    colors = _color_map()
    # Find the runtime by its license banner; '<script>' also occurs in CSS
    # comments in historical reports, so splitting on script tags is unsafe.
    runtime = document.find('* plotly.js v')
    start = document.rfind('<script', 0, runtime) if runtime >= 0 else -1
    end = document.find('</script>', runtime) if start >= 0 else -1
    if start >= 0 and end >= 0:
        end += len('</script>')
        document = (_restyle_fragment(document[:start], colors) + document[start:end]
                    + _restyle_fragment(document[end:], colors))
    else:
        document = _restyle_fragment(document, colors)
    # Historical reports were given a black standalone back-banner. Navigation
    # is now rendered once by the authenticated app shell.
    document = re.sub(r'<div style="position:sticky;top:0;z-index:9999;[^\"]*">\s*<a\b[^>]*>[^<]*</a>\s*</div>', '', document, count=1)
    style = '<style>' + _theme_css_block() + '\n' + _REPORT_CSS + '</style>'
    font = '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&amp;display=swap" rel="stylesheet">'
    document = document.replace('</head>', font + style + '</head>', 1)
    return document.replace('</body>', _THEME_SYNC + '</body>', 1)
