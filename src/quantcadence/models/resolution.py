from __future__ import annotations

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

_DISPLAY_NAMES: dict[Resolution, str] = {
    Resolution.D1: "1 Day",
    Resolution.H1: "1 Hour",
    Resolution.M30: "30 Minutes",
    Resolution.M15: "15 Minutes",
    Resolution.M5: "5 Minutes",
    Resolution.M1: "1 Minute",
}
