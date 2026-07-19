from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from quantcadence.models import Resolution
from quantcadence.strategies import Strategy, resolve_strategy

from .fees import CommissionSchedule, resolve_commission
from .fill_timing import FillTiming


@dataclass
class BacktestConfig:
    """Everything needed to run one `qc backtest` from a single TOML file --
    strategy, universe, capital, fees -- so the same file can later drive a
    live-trading process, not just this backtest command."""

    strategy: Strategy
    strategy_name: str
    symbols: list[str]
    start: datetime
    end: datetime | None
    resolution: Resolution
    capital: float
    fill_timing: FillTiming
    allow_fractional_shares: bool
    benchmark_symbols: list[str]
    commission: CommissionSchedule
    commission_description: str
    include_regulatory_fees: bool


def load_config(path: Path) -> BacktestConfig:
    with path.open("rb") as f:
        data = tomllib.load(f)

    strategy_name = data["strategy"]["name"]
    strategy_cls = resolve_strategy(strategy_name)
    strategy = strategy_cls(**data["strategy"].get("params", {}))  # dataclasses accept **kwargs directly

    bt = data["backtest"]
    start = datetime.fromisoformat(str(bt["start"]))
    end = datetime.fromisoformat(str(bt["end"])) if bt.get("end") else None

    comm = data.get("commission", {})
    # Same resolve_commission(name, rate, minimum, maximum_percent_of_trade) used by
    # the CLI's --commission flags (defined in backtest/fees.py) -- one resolver,
    # two callers, not two parallel implementations. comm["preset"] maps to `name`;
    # the custom-schedule fields (rate/minimum/maximum_percent_of_trade) are only
    # present for `type = "per-share"/"percentage"`.
    commission_name = comm.get("preset") or comm.get("type", "alpaca")
    commission = resolve_commission(
        commission_name, comm.get("rate"), comm.get("minimum", 0.0), comm.get("maximum_percent_of_trade")
    )

    return BacktestConfig(
        strategy=strategy,
        strategy_name=strategy_name,
        symbols=bt["symbols"],
        start=start,
        end=end,
        resolution=Resolution.parse(bt.get("resolution", "1d")),
        capital=float(bt.get("capital", 100_000.0)),
        fill_timing=FillTiming(bt.get("fill_timing", "close")),
        allow_fractional_shares=bt.get("allow_fractional_shares", False),
        benchmark_symbols=bt.get("benchmarks", ["SPY"]),
        commission=commission,
        commission_description=commission_name,
        include_regulatory_fees=comm.get("include_regulatory_fees", True),
    )
