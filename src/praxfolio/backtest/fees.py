from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal


class CommissionSchedule(ABC):
    """A broker's per-trade commission rule."""

    @abstractmethod
    def commission(self, shares: float, price: float, side: Literal["buy", "sell"]) -> float:
        """Dollar commission for one execution of `shares` at `price`."""


@dataclass
class ZeroCommission(CommissionSchedule):
    """Matches Alpaca's standard self-directed account: no broker commission."""

    def commission(self, shares: float, price: float, side: Literal["buy", "sell"]) -> float:
        return 0.0


@dataclass
class PerShareCommission(CommissionSchedule):
    """Per-share rate with a minimum per order, and an optional cap as a
    percent of trade notional. Covers both IBKR Fixed and IBKR Tiered."""

    rate_per_share: float
    minimum: float = 0.0
    maximum_percent_of_trade: float | None = None

    def commission(self, shares: float, price: float, side: Literal["buy", "sell"]) -> float:
        fee = max(shares * self.rate_per_share, self.minimum)
        if self.maximum_percent_of_trade is not None:
            fee = min(fee, self.maximum_percent_of_trade / 100 * shares * price)
        return fee


@dataclass
class PercentageCommission(CommissionSchedule):
    """Generic broker-agnostic percent-of-trade-value commission."""

    percent: float
    minimum: float = 0.0

    def commission(self, shares: float, price: float, side: Literal["buy", "sell"]) -> float:
        return max(shares * price * self.percent / 100, self.minimum)


@dataclass
class RegulatorySellFees(CommissionSchedule):
    """Mandatory US SEC/FINRA pass-through fees, sell orders only. Not
    broker-specific -- applies at every US broker regardless of commission
    plan. Rates drift over time; kept as named, overridable defaults rather
    than embedded magic numbers.
    """

    sec_fee_per_million: float = 22.90
    finra_taf_per_share: float = 0.000119

    def commission(self, shares: float, price: float, side: Literal["buy", "sell"]) -> float:
        if side != "sell":
            return 0.0
        return shares * price * (self.sec_fee_per_million / 1_000_000) + shares * self.finra_taf_per_share


@dataclass
class CompositeCommissionSchedule(CommissionSchedule):
    """Sums commission from multiple schedules, e.g. a broker's own
    schedule plus RegulatorySellFees layered on top."""

    schedules: tuple[CommissionSchedule, ...]

    def commission(self, shares: float, price: float, side: Literal["buy", "sell"]) -> float:
        return sum(s.commission(shares, price, side) for s in self.schedules)


ALPACA = ZeroCommission()
IBKR_FIXED = PerShareCommission(rate_per_share=0.005, minimum=1.0)
IBKR_TIERED = PerShareCommission(rate_per_share=0.0035, minimum=0.35, maximum_percent_of_trade=1.0)

PRESETS: dict[str, CommissionSchedule] = {
    "alpaca": ALPACA,
    "ibkr-fixed": IBKR_FIXED,
    "ibkr-tiered": IBKR_TIERED,
    "zero": ZeroCommission(),
}


def resolve_commission(
    name: str,
    rate: float | None,
    minimum: float,
    maximum_percent_of_trade: float | None,
) -> CommissionSchedule:
    """Resolve a commission schedule by preset name, or build a custom one.

    `name` is a preset ("alpaca", "ibkr-fixed", "ibkr-tiered", "zero") or a
    custom schedule type ("per-share", "percentage"), in which case `rate`
    is required and interpreted contextually ($/share or percent-of-notional).
    """
    key = name.strip().lower()
    if key in PRESETS:
        return PRESETS[key]
    if key == "per-share":
        if rate is None:
            raise ValueError("rate is required when commission is 'per-share'")
        return PerShareCommission(rate_per_share=rate, minimum=minimum, maximum_percent_of_trade=maximum_percent_of_trade)
    if key == "percentage":
        if rate is None:
            raise ValueError("rate is required when commission is 'percentage'")
        return PercentageCommission(percent=rate, minimum=minimum)
    valid = ", ".join(list(PRESETS) + ["per-share", "percentage"])
    raise ValueError(f"Unknown commission schedule '{name}'. Valid options: {valid}")
