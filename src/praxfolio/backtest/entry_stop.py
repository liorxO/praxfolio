from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyProfitGuard:
    """Once peak gain since entry first reaches min_gain_percent, raises the
    entry stop from its original (below-entry) level up to
    stop_above_entry_percent above entry -- locking in SOME gain before a
    milestone-gain trailing stop's own first milestone (which can require a
    much bigger move, e.g. 10%) ever gets a chance to. Independent of
    whatever trailing_stop (if any) is configured: this upgrades the FIXED
    entry stop itself, not the trailing stop, so it protects a trade even
    when no trailing_stop is configured at all.

    stop_above_entry_percent must be LESS than min_gain_percent -- the trade
    must have already gained more than what's being locked in, or the new
    stop would sit at or above the exact price that just activated it,
    triggering immediately instead of actually protecting anything (same
    reasoning as MilestoneGainCaptureTrailingStop.stop_rise_percent <
    price_rise_percent)."""

    min_gain_percent: float
    stop_above_entry_percent: float

    def __post_init__(self) -> None:
        if self.min_gain_percent <= 0:
            raise ValueError("min_gain_percent must be > 0")
        if self.stop_above_entry_percent <= 0:
            raise ValueError("stop_above_entry_percent must be > 0")
        if self.stop_above_entry_percent >= self.min_gain_percent:
            raise ValueError("stop_above_entry_percent must be < min_gain_percent")


@dataclass
class EntryStop:
    """The engine-level fixed stop, active from the moment of entry --
    checked every bar in walk.py's exits loop alongside (and possibly
    tighter than) any configured trailing_stop. Not always a LOSS despite
    the exit_reason still tagging it "stop_loss" (see reentry_policy.py) --
    once early_profit_guard raises it above entry, hitting it locks in a
    win, hence this class's own name doesn't say "loss" the way the older
    bare field did. percent is SIGNED (e.g. -5.0 for 5% below entry) -- a
    below-entry offset, not a magnitude.

    early_profit_guard is an optional upgrade: once configured, it can
    raise this stop ABOVE entry once the trade has gained enough (see that
    class's own docstring) -- None (the default) leaves the stop at
    `percent` for the whole life of the trade, the original/simpler
    behavior."""

    percent: float
    early_profit_guard: EarlyProfitGuard | None = None

    def __post_init__(self) -> None:
        if self.percent >= 0:
            raise ValueError("percent must be < 0 (a signed offset below entry, e.g. -5.0)")

    def stop_price(self, entry_price: float, best_price_since_entry: float) -> float:
        """The stop's CURRENT level for a still-open position: `percent`
        below entry by default, or -- once early_profit_guard is configured
        AND peak gain since entry has reached its min_gain_percent --
        raised to stop_above_entry_percent above entry instead. Uses
        best_price_since_entry (the peak), not the current bar's price, so
        the guard stays activated even after price later pulls back below
        the min_gain_percent level -- same "ratchets, never un-ratchets"
        philosophy as every TrailingStop."""
        if self.early_profit_guard is not None:
            gain_percent = (best_price_since_entry - entry_price) / entry_price * 100
            if gain_percent >= self.early_profit_guard.min_gain_percent:
                return entry_price * (1 + self.early_profit_guard.stop_above_entry_percent / 100)
        return entry_price * (1 + self.percent / 100)


def resolve_entry_stop(
    percent: float | None,
    guard_min_gain_percent: float | None,
    guard_stop_above_entry_percent: float | None,
) -> EntryStop | None:
    """None (percent omitted) disables the fixed entry stop entirely,
    mirroring resolve_trailing_stop's own None-means-off convention. The two
    guard_* params must be given together or not at all, same "both or
    neither" pattern as resolve_trailing_stop's own gain-capture/
    milestone-gain params -- and only make sense once percent itself is
    configured (there's no stop to raise otherwise)."""
    if percent is None:
        if guard_min_gain_percent is not None or guard_stop_above_entry_percent is not None:
            raise ValueError("early_profit_guard requires percent (the base entry stop) to be configured too")
        return None
    guard = None
    if guard_min_gain_percent is not None or guard_stop_above_entry_percent is not None:
        if guard_min_gain_percent is None or guard_stop_above_entry_percent is None:
            raise ValueError(
                "early_profit_guard needs both min_gain_percent and stop_above_entry_percent, or neither"
            )
        guard = EarlyProfitGuard(
            min_gain_percent=guard_min_gain_percent, stop_above_entry_percent=guard_stop_above_entry_percent
        )
    return EntryStop(percent=percent, early_profit_guard=guard)
