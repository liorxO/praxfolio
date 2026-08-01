from __future__ import annotations

from abc import ABC, abstractmethod

from praxfolio.models import BarSeries, DataRequest, Resolution, SymbolInfo


class DataSource(ABC):
    """A provider of historical market bars.

    Implementations (Yahoo Finance today; CSV, Alpha Vantage, crypto
    exchanges, or a caching wrapper later) all satisfy this interface,
    so callers never depend on a concrete provider.
    """

    @abstractmethod
    def get_bars(self, request: DataRequest) -> BarSeries:
        """Fetch bars for the request, raising DataSourceError on failure."""

    def supports(self, resolution: Resolution) -> bool:
        return True

    def get_symbol_info(self, symbol: str) -> SymbolInfo:
        """Best-effort display metadata (company/fund name + exchange) --
        purely cosmetic, never required for the backtest itself. Default:
        unknown (None, None), for providers that don't expose this (e.g. a
        future CSV data source); only YahooDataSource overrides it today."""
        return SymbolInfo(name=None, exchange=None)
