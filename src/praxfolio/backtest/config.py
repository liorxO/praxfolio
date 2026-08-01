from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from praxfolio.models import Resolution
from praxfolio.strategies import Strategy, resolve_strategy

from .fees import CommissionSchedule, resolve_commission
from .fill_timing import FillTiming
from .reentry_policy import resolve_reentry_policy
from .trailing_stop import resolve_trailing_stop


@dataclass
class BacktestConfig:
    """Everything needed to run one `pf backtest` from a single TOML file --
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
    cash_yield_percent: float | None
    benchmark_symbols: list[str]
    commission: CommissionSchedule
    commission_description: str
    include_regulatory_fees: bool


def load_config(path: Path) -> BacktestConfig:
    # YAML by extension (.yaml/.yml) -- everything else (.toml, no
    # extension) stays TOML, the original/still-default format. Both parse
    # to the identical plain dict/list/scalar shape consumed below, so
    # nothing past this branch cares which file was actually read.
    if path.suffix in (".yaml", ".yml"):
        data = yaml.safe_load(path.read_text())
    else:
        with path.open("rb") as f:
            data = tomllib.load(f)

    # Top-level tables, siblings of [commission] -- engine-level concerns
    # like commission, not strategy-specific params, so they don't belong
    # nested inside [strategy.params]. Resolved here (not left as raw
    # dicts) and injected into the strategy's own params before
    # construction, same as commission is resolved once here rather than
    # wherever each caller happens to need it.
    ts_cfg = data.get("trailing_stop", {})
    trailing_stop = resolve_trailing_stop(
        ts_cfg.get("mode"),
        ts_cfg.get("percent"),
        ts_cfg.get("atr_period", 22),
        ts_cfg.get("atr_multiplier", 3.0),
        ts_cfg.get("price_rise_percent"),
        ts_cfg.get("stop_rise_percent"),
    )
    rp_cfg = data.get("reentry_policy", {})
    reentry_policy = resolve_reentry_policy(
        rp_cfg.get("name", "always"),
        rp_cfg.get("cooldown_bars"),
        rp_cfg.get("recovery_percent"),
    )

    strategy_name = data["strategy"]["name"]
    strategy_cls = resolve_strategy(strategy_name)
    strategy_params = {
        **data["strategy"].get("params", {}),
        "trailing_stop": trailing_stop,
        "reentry_policy": reentry_policy,
    }
    strategy = strategy_cls(**strategy_params)  # dataclasses accept **kwargs directly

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
        cash_yield_percent=bt.get("cash_yield_percent"),
        benchmark_symbols=bt.get("benchmarks", ["SPY"]),
        commission=commission,
        commission_description=commission_name,
        include_regulatory_fees=comm.get("include_regulatory_fees", True),
    )
