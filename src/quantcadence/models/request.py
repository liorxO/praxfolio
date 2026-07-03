from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .resolution import Resolution


@dataclass(frozen=True)
class DataRequest:
    """A request for historical bars of a single symbol.

    The single currency handed to any :class:`~quantcadence.data.DataSource`;
    future backtest configurations build on it as well.
    """

    symbol: str
    start: datetime
    end: datetime
    resolution: Resolution = Resolution.D1

    def __post_init__(self) -> None:
        if not self.symbol or not self.symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        object.__setattr__(self, "symbol", self.symbol.strip().upper())
        if self.start >= self.end:
            raise ValueError(
                f"start ({self.start:%Y-%m-%d %H:%M}) must be before "
                f"end ({self.end:%Y-%m-%d %H:%M})"
            )
