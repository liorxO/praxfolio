from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .resolution import Resolution

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass
class BarSeries:
    """OHLCV bars for one symbol at one resolution.

    The universal market-data container: charts render it today, and
    strategies/the backtest engine will consume it in later steps.

    ``df`` must have a ``DatetimeIndex`` and the columns
    ``open, high, low, close, volume``.
    """

    symbol: str
    resolution: Resolution
    df: pd.DataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.df.index, pd.DatetimeIndex):
            raise ValueError("BarSeries.df must be indexed by a DatetimeIndex")
        missing = [c for c in REQUIRED_COLUMNS if c not in self.df.columns]
        if missing:
            raise ValueError(f"BarSeries.df is missing columns: {missing}")
        if self.df.empty:
            raise ValueError(f"BarSeries for {self.symbol} contains no bars")

    def __len__(self) -> int:
        return len(self.df)

    @property
    def start(self) -> pd.Timestamp:
        return self.df.index[0]

    @property
    def end(self) -> pd.Timestamp:
        return self.df.index[-1]

    @property
    def closes(self) -> pd.Series:
        return self.df["close"]

    @property
    def volumes(self) -> pd.Series:
        return self.df["volume"]

    @property
    def raw_closes(self) -> pd.Series:
        """The as-traded close on each bar's own date -- i.e. what this
        column would show WITHOUT any of the symbol's later stock splits
        retroactively baked in, unlike `closes` (Yahoo's default
        split-adjusted series, needed for indicator/return continuity --
        see YahooDataSource._normalize). A heavily reverse-split product
        (e.g. UVXY, split 13 times since 2012) has a `closes` value in the
        billions for an old date purely from compounding EVERY split that
        happened AFTER it; `raw_closes` is the real, historical, dollar
        price a share actually traded at that day -- the one that belongs
        in an affordability/share-count check (see walk.py's entries loop).
        Falls back to `closes` itself when no "raw_close" column was
        computed for this BarSeries (e.g. hand-built bars in a test, or a
        symbol with no split history at all -- the two are identical in
        that case anyway, so there's nothing to fall back FROM)."""
        return self.df["raw_close"] if "raw_close" in self.df.columns else self.closes

    @property
    def raw_opens(self) -> pd.Series:
        """Same as raw_closes, for the "open" column -- needed by
        FillTiming.NEXT_OPEN's own fill price (see _apply_fill_timing in
        walk.py), which fills at a bar's open rather than its close."""
        return self.df["raw_open"] if "raw_open" in self.df.columns else self.df["open"]

    @property
    def raw_highs(self) -> pd.Series:
        """Same as raw_closes, for the "high" column -- needed alongside
        raw_opens/raw_lows/raw_closes for a candlestick to render as-traded
        instead of split-adjusted."""
        return self.df["raw_high"] if "raw_high" in self.df.columns else self.df["high"]

    @property
    def raw_lows(self) -> pd.Series:
        """Same as raw_closes, for the "low" column."""
        return self.df["raw_low"] if "raw_low" in self.df.columns else self.df["low"]

    @property
    def raw_ohlc(self) -> pd.DataFrame:
        """Open/high/low/close together on the raw (as-traded) scale -- for
        a candlestick or any other display that should show what a share
        actually cost, as opposed to indicator/return math which needs the
        adjusted scale (see raw_closes)."""
        return pd.DataFrame({
            "open": self.raw_opens, "high": self.raw_highs,
            "low": self.raw_lows, "close": self.raw_closes,
        })

    @property
    def split_adjustment_ratio(self) -> pd.Series:
        """Per-bar factor that converts an adjusted-scale dollar value dated
        on one of this series' own bars into its raw (as-traded) equivalent
        as of that SAME bar -- exactly raw_closes/closes (both already on
        this bar's own date), so it's 1.0 wherever there's no split
        history. See to_raw for the actual conversion."""
        return self.raw_closes / self.closes

    def to_raw(self, series: pd.Series) -> pd.Series:
        """Converts a dollar-denominated series -- e.g. an SMA computed from
        `closes` -- into raw/as-traded-equivalent terms, by multiplying each
        point by THAT SAME bar's own split_adjustment_ratio. Exact (not an
        approximation): both `series` and `closes` are adjusted-scale
        quantities dated at the same bar, so the same per-bar factor that
        recovers raw_close from close recovers this series' raw-equivalent
        too. Not valid for a bounded oscillator like RSI (0-100, not a
        dollar amount) -- only for another price-scale quantity."""
        return series * self.split_adjustment_ratio.reindex(series.index)
