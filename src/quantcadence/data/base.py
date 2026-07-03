from __future__ import annotations

from abc import ABC, abstractmethod

from quantcadence.models import BarSeries, DataRequest, Resolution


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
