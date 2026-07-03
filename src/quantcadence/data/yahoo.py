from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

# yfinance logs raw HTTP errors on its own; we surface failures as
# DataSourceError with a friendlier message instead.
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

from quantcadence.models import REQUIRED_COLUMNS, BarSeries, DataRequest

from .base import DataSource
from .errors import DataSourceError, ResolutionLimitError, SymbolNotFoundError


class YahooDataSource(DataSource):
    """Fetches bars from Yahoo Finance via yfinance. No API key required."""

    def get_bars(self, request: DataRequest) -> BarSeries:
        self._check_lookback(request)
        try:
            raw = yf.download(
                request.symbol,
                start=request.start,
                end=request.end,
                interval=request.resolution.yfinance_interval,
                auto_adjust=True,
                progress=False,
            )
        except Exception as exc:
            raise DataSourceError(
                f"Yahoo Finance request failed for {request.symbol}: {exc}"
            ) from exc

        if raw is None or raw.empty:
            raise SymbolNotFoundError(
                f"No data for '{request.symbol}' at {request.resolution.value} between "
                f"{request.start:%Y-%m-%d} and {request.end:%Y-%m-%d}. "
                "Check the ticker symbol and date range."
            )

        return BarSeries(
            symbol=request.symbol,
            resolution=request.resolution,
            df=self._normalize(raw),
        )

    @staticmethod
    def _check_lookback(request: DataRequest) -> None:
        limit = request.resolution.max_lookback
        if limit is None:
            return
        start = request.start
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) - start > limit:
            raise ResolutionLimitError(
                f"Yahoo Finance only provides {request.resolution.value} bars for the "
                f"last ~{limit.days} days, but the requested start is "
                f"{request.start:%Y-%m-%d}. Use a later --start or a coarser resolution."
            )

    @staticmethod
    def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
        df = raw.copy()
        # yfinance returns MultiIndex columns like ("Close", "AAPL")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns={c: str(c).lower() for c in df.columns})
        df = df[list(REQUIRED_COLUMNS)]
        df.index = pd.to_datetime(df.index, utc=True)
        df.index.name = "time"
        return df.dropna(how="any").sort_index()
