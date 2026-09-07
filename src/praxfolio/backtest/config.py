from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from praxfolio.models import Resolution
from praxfolio.strategies import Strategy, resolve_strategy

from .entry_stop import resolve_entry_stop
from .fees import CommissionSchedule, resolve_commission
from .fill_timing import FillTiming
from .reentry_policy import AlwaysReentryPolicy, resolve_reentry_policy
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
    contribution_amount: float | None
    contribution_frequency: str | None
    benchmark_symbols: list[str]
    commission: CommissionSchedule
    commission_description: str
    include_regulatory_fees: bool
    description: str | None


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
    return config_from_dict(data)


def config_from_dict(data: dict) -> BacktestConfig:
    """The actual dict-shape -> BacktestConfig resolution, split out of
    load_config() so a caller that already HAS this dict shape (e.g. the web
    UI, building it from form fields rather than a file) can resolve it the
    exact same way a hand-written YAML/TOML file would -- one resolver, two
    entry points, never two parallel implementations that could drift."""
    # Top-level tables, siblings of [commission] -- engine-level concerns
    # like commission, not strategy-specific params, so they don't belong
    # nested inside [strategy.params]. Resolved here (not left as raw
    # dicts) and injected into the strategy's own params before
    # construction, same as commission is resolved once here rather than
    # wherever each caller happens to need it.
    #
    # [stop] groups entry/trailing together -- both answer the same
    # question ("what can force this trade out at a bad moment"), unlike
    # [reentry_policy] which restricts RE-entry after an exit already
    # happened and stays a separate top-level table.
    stop_cfg = data.get("stop", {})
    # A master toggle one level above [stop.entry]/[stop.trailing]'s own
    # enabled flags -- False here disables BOTH at once regardless of what
    # either child says individually, without touching either child's own
    # values. True (the default) defers entirely to each child's own flag,
    # same as today.
    stop_active = stop_cfg.get("enabled", True)

    ts_cfg = stop_cfg.get("trailing", {})
    # enabled: false is a toggle, not a delete -- it leaves mode/percent/etc.
    # in place so a trailing stop can be switched off for a run without
    # losing its configured values (same effect as omitting the whole
    # [stop.trailing] table, just without editing it back in later).
    trailing_stop = (
        resolve_trailing_stop(
            ts_cfg.get("mode"),
            ts_cfg.get("percent"),
            ts_cfg.get("atr_period", 22),
            ts_cfg.get("atr_multiplier", 3.0),
            ts_cfg.get("price_rise_percent"),
            ts_cfg.get("stop_rise_percent"),
            ts_cfg.get("milestone_size_percent"),
            ts_cfg.get("stop_above_prev_milestone_percent"),
        )
        if stop_active and ts_cfg.get("enabled", True)
        else None
    )

    es_cfg = stop_cfg.get("entry", {})
    guard_cfg = es_cfg.get("early_profit_guard", {})
    # Same enabled-toggle reasoning as [stop.trailing] above, one level
    # deeper -- early_profit_guard can be switched off without losing its
    # own min_gain_percent/stop_above_entry_percent values either.
    guard_active = guard_cfg.get("enabled", True)
    entry_stop = (
        resolve_entry_stop(
            es_cfg.get("percent"),
            guard_cfg.get("min_gain_percent") if guard_active else None,
            guard_cfg.get("stop_above_entry_percent") if guard_active else None,
        )
        if stop_active and es_cfg.get("enabled", True)
        else None
    )

    rp_cfg = data.get("reentry_policy", {})
    # enabled: false is the same toggle-not-delete convention as [stop]'s --
    # falls back to AlwaysReentryPolicy (no restriction) while leaving
    # name/reentry_buffer_percent/etc. untouched in the file for whenever
    # it's switched back on.
    reentry_policy = (
        resolve_reentry_policy(
            rp_cfg.get("name", "always"),
            rp_cfg.get("cooldown_bars"),
            rp_cfg.get("reentry_buffer_percent"),
            rp_cfg.get("milestones_back", 0),
        )
        if rp_cfg.get("enabled", True)
        else AlwaysReentryPolicy()
    )

    # [contribution] -- another top-level table, sibling of [stop]/
    # [reentry_policy] above -- a periodic DCA deposit, engine-level like
    # cash_yield_percent (see BacktestConfig.contribution_amount), not a
    # strategy param. enabled: false is the same toggle-not-delete
    # convention as [stop]/[reentry_policy]: it leaves amount/frequency in
    # place so the deposit can be switched off for a run without losing its
    # configured values. amount is required to actually turn contributions
    # on -- an [contribution] table with no amount (or enabled=false)
    # behaves exactly like an absent table.
    contrib_cfg = data.get("contribution", {})
    contribution_amount = contrib_cfg.get("amount") if contrib_cfg.get("enabled", True) else None
    contribution_frequency = contrib_cfg.get("frequency", "monthly") if contribution_amount else None

    strategy_name = data["strategy"]["name"]
    strategy_cls = resolve_strategy(strategy_name)
    strategy_params = {
        **data["strategy"].get("params", {}),
        "entry_stop": entry_stop,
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
        contribution_amount=contribution_amount,
        contribution_frequency=contribution_frequency,
        benchmark_symbols=bt.get("benchmarks", ["SPY"]),
        commission=commission,
        commission_description=commission_name,
        include_regulatory_fees=comm.get("include_regulatory_fees", True),
        # [report] is siblings-of-[commission] report-only metadata -- never
        # read by the strategy/engine, just carried through to the HTML
        # report's own Description card (see cli.py/EquityChart). Omitting
        # it entirely (or leaving description unset) renders no such card at
        # all, same "absent means don't show it" convention as every other
        # optional report element.
        description=data.get("report", {}).get("description"),
    )
