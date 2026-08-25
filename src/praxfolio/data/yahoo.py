from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

# yfinance logs raw HTTP errors on its own; we surface failures as
# DataSourceError with a friendlier message instead.
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

from praxfolio.models import REQUIRED_COLUMNS, BarSeries, DataRequest, SymbolInfo

from .base import DataSource
from .errors import DataSourceError, ResolutionLimitError, SymbolNotFoundError

# yfinance's `exchange` field is a short internal code, not the readable
# name a report should show -- mapped to the common display name investors
# actually recognize; anything not covered here just falls back to the raw
# code as-is (still better than nothing, just less polished).
_EXCHANGE_DISPLAY_NAMES = {
    "NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ",
    "NYQ": "NYSE", "PCX": "NYSE Arca", "ASE": "NYSE American", "BATS": "BATS",
}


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

        df = self._normalize(raw)
        df = self._add_raw_prices(df, request)
        return BarSeries(
            symbol=request.symbol,
            resolution=request.resolution,
            df=df,
        )

    def _add_raw_prices(self, df: pd.DataFrame, request: DataRequest) -> pd.DataFrame:
        """Adds the as-traded open/high/low/close -- split-adjusted (so it
        stays continuous across a split, no artificial jump) but NOT
        dividend-adjusted -- alongside the existing fully-adjusted ones
        used everywhere else. See BarSeries.raw_closes' own docstring for
        why walk.py's entries loop and the price charts need this literal,
        matches-what-a-real-chart-shows scale instead.

        Sourced from a second request with auto_adjust=False: Yahoo/
        yfinance always keeps OHLC split-adjusted regardless of that flag
        (confirmed empirically -- no discontinuity on a split date), only
        the dividend adjustment toggles on it. That makes this "Close" the
        one that matches a real chart (e.g. TradingView's default view),
        whereas `df`'s own "close" above (auto_adjust=True) is ALSO
        dividend-adjusted -- needed for indicator/return continuity, but
        wrong for a literal dollar-for-dollar price display: naively
        reconstructing a "raw" price by re-applying a split ratio on top
        of that already-split-adjusted column double-adjusts it, inflating
        (or for a reverse split, deflating) every older bar.

        Best-effort: any failure on this second request (rate limit,
        transient network error) just leaves `df` without the raw_*
        columns, so raw_closes/raw_opens fall back to the adjusted series
        -- identical to today's behavior, never a hard failure over a
        purely-additive enhancement."""
        try:
            unadjusted = yf.download(
                request.symbol,
                start=request.start,
                end=request.end,
                interval=request.resolution.yfinance_interval,
                auto_adjust=False,
                progress=False,
            )
        except Exception:
            return df
        if unadjusted is None or unadjusted.empty:
            return df
        if isinstance(unadjusted.columns, pd.MultiIndex):
            unadjusted.columns = unadjusted.columns.get_level_values(0)
        unadjusted.index = pd.to_datetime(unadjusted.index, utc=True)
        df = df.copy()
        df["raw_open"] = unadjusted["Open"].reindex(df.index)
        df["raw_high"] = unadjusted["High"].reindex(df.index)
        df["raw_low"] = unadjusted["Low"].reindex(df.index)
        df["raw_close"] = unadjusted["Close"].reindex(df.index)
        return df

    def get_symbol_info(self, symbol: str) -> SymbolInfo:
        # Best-effort only -- yfinance's .info hits a separate endpoint from
        # get_bars() and can fail (rate limit, delisted/obscure ticker,
        # transient network error) independent of whether the price bars
        # themselves fetched fine, so any failure here degrades to unknown
        # rather than failing the whole report.
        try:
            info = yf.Ticker(symbol).info
        except Exception:
            return SymbolInfo(name=None, exchange=None)
        name = info.get("longName") or info.get("shortName")
        exchange_code = info.get("exchange")
        exchange = _EXCHANGE_DISPLAY_NAMES.get(exchange_code, exchange_code)
        return SymbolInfo(name=name, exchange=exchange)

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
