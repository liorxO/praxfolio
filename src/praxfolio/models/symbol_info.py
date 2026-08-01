from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SymbolInfo:
    """Best-effort display metadata for a ticker -- the company/fund's full
    name and which exchange it trades on, shown next to the ticker in the
    HTML report's header (see EquityChart._symbol_pill_html). Either field
    (or the whole lookup) can come back None if the data provider doesn't
    have it or the request fails -- this is purely cosmetic, never
    something the backtest itself depends on, so callers degrade to
    showing just the ticker rather than failing."""

    name: str | None
    exchange: str | None
