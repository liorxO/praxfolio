from __future__ import annotations

import math
from datetime import timedelta
from enum import Enum


class Resolution(str, Enum):
    """Bar time resolution.

    Owns per-resolution knowledge (provider interval string, lookback
    limits) so validation lives with the model rather than being
    scattered across data sources.
    """

    D1 = "1d"
    H1 = "1h"
    M30 = "30m"
    M15 = "15m"
    M5 = "5m"
    M1 = "1m"

    @property
    def yfinance_interval(self) -> str:
        return self.value

    @property
    def display_name(self) -> str:
        """Human-readable bar length, e.g. "1 Day", "15 Minutes"."""
        return _DISPLAY_NAMES[self]

    @property
    def max_lookback(self) -> timedelta | None:
        """How far back bars are available at this resolution, or None if unlimited.

        Yahoo Finance's documented intraday limits, used as a conservative
        common denominator.
        """
        return _MAX_LOOKBACK[self]

    def warmup_calendar_days(self, bars: int) -> int:
        """Calendar days to fetch before a requested start so `bars` worth
        of this resolution's own bars are available for a rolling-window
        indicator's warm-up, converting bar count -> trading days (via this
        resolution's own bars-per-trading-day) -> calendar days (~7/5 for
        weekends, plus fixed padding for holidays). Deliberately generous,
        not exact -- overshooting just means a few extra rows get fetched
        and then trimmed, undershooting would silently leave the indicator
        NaN for a few days it shouldn't be."""
        if bars <= 0:
            return 0
        trading_days = math.ceil(bars / _BARS_PER_TRADING_DAY[self])
        return math.ceil(trading_days * 7 / 5) + 10

    @classmethod
    def parse(cls, value: str) -> Resolution:
        try:
            return cls(value.strip().lower())
        except ValueError:
            valid = ", ".join(r.value for r in cls)
            raise ValueError(
                f"Unknown resolution '{value}'. Valid resolutions: {valid}"
            ) from None


_MAX_LOOKBACK: dict[Resolution, timedelta | None] = {
    Resolution.D1: None,
    Resolution.H1: timedelta(days=730),
    Resolution.M30: timedelta(days=60),
    Resolution.M15: timedelta(days=60),
    Resolution.M5: timedelta(days=60),
    Resolution.M1: timedelta(days=30),
}

_BARS_PER_TRADING_DAY: dict[Resolution, float] = {
    Resolution.D1: 1,
    Resolution.H1: 7,  # ~6.5-hour US equity session, rounded up
    Resolution.M30: 13,
    Resolution.M15: 26,
    Resolution.M5: 78,
    Resolution.M1: 390,
}

_DISPLAY_NAMES: dict[Resolution, str] = {
    Resolution.D1: "1 Day",
    Resolution.H1: "1 Hour",
    Resolution.M30: "30 Minutes",
    Resolution.M15: "15 Minutes",
    Resolution.M5: "5 Minutes",
    Resolution.M1: "1 Minute",
}
