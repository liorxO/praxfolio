from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from praxfolio.models import BarSeries


@dataclass(frozen=True)
class LastExit:
    """A symbol's most recent closed trade's exit date + reason, remembered
    by walk() after a position closes so a ReentryPolicy can react to it on
    later entry checks for that symbol."""

    date: pd.Timestamp
    reason: Literal["signal", "stop_loss", "trailing_stop"]
    # The closed trade's own entry (buying) price -- always available
    # regardless of reason. Only StopLossRecoveryReentryPolicy reads this,
    # as the recovery baseline for a "stop_loss" exit -- see that class.
    entry_price: float
    # The fixed stop-loss or trailing-stop LEVEL that was actually breached
    # to cause this exit (whichever of the two was tighter, if both were
    # configured -- see walk.py's exits loop) -- None for a "signal" exit,
    # which has no such level. Only TrailingStopRecoveryReentryPolicy reads
    # this, as the recovery baseline for a "trailing_stop" exit -- the other
    # policies only care about `reason`/`date`.
    stop_price: float | None = None
    # The closed trade's full (date, milestone_number, stop_level_at_that_milestone)
    # history -- a copy of Trade.milestone_events at the moment this trade
    # closed (see that field's own docstring). Only
    # TrailingStopRecoveryReentryPolicy reads this, and only when
    # milestones_back > 0 -- it needs an EARLIER milestone's stop level than
    # the one that actually fired, not just the final one already captured
    # by `stop_price` above. Empty whenever the trailing stop never
    # ratcheted at all (or wasn't configured).
    # Empty for a continuous (non-milestone-based) trailing-stop mode too --
    # percent/atr/gain-capture have no discrete milestone concept at all
    # (only MilestoneGainCaptureTrailingStop overrides
    # TrailingStop.current_milestone to return a real number), so this is a
    # real, reachable case, not just a theoretical one -- see
    # TrailingStopRecoveryReentryPolicy.milestones_back.
    milestone_events: tuple[tuple[pd.Timestamp, int, float, float], ...] = ()


class ReentryPolicy(ABC):
    """Gates a fresh entry for a symbol that's not currently open, given
    that symbol's most recent exit (if any). Engine-owned like
    Strategy.entry_stop/trailing_stop; checked in walk.py's
    entries loop alongside (not instead of) buy_trigger."""

    @abstractmethod
    def allow_entry(
        self,
        symbol: str,
        t: pd.Timestamp,
        last_exit: LastExit | None,
        buy_trigger: pd.Series,
        bars: BarSeries,
    ) -> bool:
        """True if a new entry into `symbol` at `t` (buy_trigger already
        confirmed True there) is allowed. `last_exit` is None if this symbol
        has never closed a trade before -- including its very first-ever
        entry -- and every concrete policy below treats that as
        unconditionally allowed."""


@dataclass
class AlwaysReentryPolicy(ReentryPolicy):
    """No restriction -- current/default behavior."""

    def allow_entry(self, symbol, t, last_exit, buy_trigger, bars) -> bool:
        return True


@dataclass
class StopLossCooldownReentryPolicy(ReentryPolicy):
    """Blocks re-entry for cooldown_bars bars after a FIXED stop-loss exit
    specifically (see TrailingStopCooldownReentryPolicy for the
    trailing-stop counterpart) -- a signal exit or trailing-stop exit
    imposes none under this policy."""

    cooldown_bars: int

    def __post_init__(self) -> None:
        if self.cooldown_bars < 1:
            raise ValueError("cooldown_bars must be >= 1")

    def allow_entry(self, symbol, t, last_exit, buy_trigger, bars) -> bool:
        if last_exit is None or last_exit.reason != "stop_loss":
            return True
        bars_elapsed = bars.df.index.get_loc(t) - bars.df.index.get_loc(last_exit.date)
        return bars_elapsed >= self.cooldown_bars


@dataclass
class TrailingStopCooldownReentryPolicy(ReentryPolicy):
    """Blocks re-entry for cooldown_bars bars after a TrailingStop exit
    specifically (see StopLossCooldownReentryPolicy for the fixed-stop-loss
    counterpart) -- a signal exit or fixed stop-loss exit imposes none under
    this policy."""

    cooldown_bars: int

    def __post_init__(self) -> None:
        if self.cooldown_bars < 1:
            raise ValueError("cooldown_bars must be >= 1")

    def allow_entry(self, symbol, t, last_exit, buy_trigger, bars) -> bool:
        if last_exit is None or last_exit.reason != "trailing_stop":
            return True
        bars_elapsed = bars.df.index.get_loc(t) - bars.df.index.get_loc(last_exit.date)
        return bars_elapsed >= self.cooldown_bars


@dataclass
class StopLossFreshConfirmationReentryPolicy(ReentryPolicy):
    """After a FIXED stop-loss exit specifically (see
    TrailingStopFreshConfirmationReentryPolicy for the trailing-stop
    counterpart), requires buy_trigger to have gone False at least once
    (from the exit bar up to, but excluding, `t`) before allowing a new
    entry -- rejects riding the same still-true trigger that was active
    through the exit (a sharp whipsaw dip can hit a fixed stop while the
    underlying buy condition never actually broke). A signal exit or
    trailing-stop exit imposes no restriction under this policy."""

    def allow_entry(self, symbol, t, last_exit, buy_trigger, bars) -> bool:
        if last_exit is None or last_exit.reason != "stop_loss":
            return True
        idx = bars.df.index
        window = buy_trigger.iloc[idx.get_loc(last_exit.date) : idx.get_loc(t)]
        return bool((~window).any())


@dataclass
class TrailingStopFreshConfirmationReentryPolicy(ReentryPolicy):
    """After a TrailingStop exit specifically (see
    StopLossFreshConfirmationReentryPolicy for the fixed-stop-loss
    counterpart), requires buy_trigger to have gone False at least once
    (from the exit bar up to, but excluding, `t`) before allowing a new
    entry -- rejects riding the same still-true trigger that was active
    through the exit (a pullback can clip an already-ratcheted trailing
    stop while the underlying buy condition never actually broke). A signal
    exit or fixed stop-loss exit imposes no restriction under this policy."""

    def allow_entry(self, symbol, t, last_exit, buy_trigger, bars) -> bool:
        if last_exit is None or last_exit.reason != "trailing_stop":
            return True
        idx = bars.df.index
        window = buy_trigger.iloc[idx.get_loc(last_exit.date) : idx.get_loc(t)]
        return bool((~window).any())


@dataclass
class StopLossRecoveryReentryPolicy(ReentryPolicy):
    """After a FIXED stop-loss exit specifically (Strategy.entry_stop
    firing -- see TrailingStopRecoveryReentryPolicy for the trailing-stop
    counterpart), blocks re-entry until price closes at least
    reentry_buffer_percent above the ORIGINAL BUYING price of the trade that
    got stopped out -- a real price-based confirmation that the stop-out was
    noise rather than another attempt right into the same whipsaw. The
    fixed stop's level itself is set purely by risk tolerance (e.g. "5%
    below entry"), not by any market structure, so recovery is measured off
    entry_price instead -- a stricter bar than just clearing the stop level.
    A trailing-stop exit or a signal exit impose no restriction under this
    policy (use TrailingStopRecoveryReentryPolicy for the former)."""

    reentry_buffer_percent: float

    def __post_init__(self) -> None:
        # 0 is a real, meaningful setting here (not a degenerate no-op like
        # it would be for e.g. PercentTrailingStop.percent) -- it just means
        # "must close back AT OR ABOVE entry_price, no extra buffer above
        # it." Only negative is rejected: that would allow re-entry while
        # price is still below the level it got stopped out at, which
        # defeats the point of a RECOVERY confirmation.
        if self.reentry_buffer_percent < 0:
            raise ValueError("reentry_buffer_percent must be >= 0")

    def allow_entry(self, symbol, t, last_exit, buy_trigger, bars) -> bool:
        if last_exit is None or last_exit.reason != "stop_loss":
            return True
        threshold = last_exit.entry_price * (1 + self.reentry_buffer_percent / 100)
        return bars.closes.loc[t] >= threshold


@dataclass
class TrailingStopRecoveryReentryPolicy(ReentryPolicy):
    """After a TrailingStop exit specifically (see StopLossRecoveryReentryPolicy
    for the fixed-stop-loss counterpart), blocks re-entry until price closes
    at least reentry_buffer_percent above a baseline taken from the trade's
    own milestone history -- a real price-based confirmation that the
    pullback was noise rather than another attempt right into the same
    whipsaw. Unlike the fixed stop-loss, that history DOES reflect real
    recent price structure (it only ever ratchets up on a favorable move),
    so recovery is measured off a stop level from it rather than the
    original entry price. A fixed stop-loss exit or a signal exit impose no
    restriction under this policy (use StopLossRecoveryReentryPolicy for the
    former).

    milestones_back controls WHICH milestone's stop level is the baseline: 0
    (default) = the exact level that actually fired (last_exit.stop_price,
    always available regardless of trailing-stop mode) -- the original,
    simplest behavior. A higher value walks back that many recorded
    milestones from the peak milestone reached instead -- e.g.
    milestones_back=2 on a trade that ratcheted up to milestone 5 uses
    milestone 3's stop level, a lower (easier to reclaim) bar than the one
    that actually fired.

    milestones_back is a REQUESTED depth, not a guarantee -- it's a
    best-effort ask that SATURATES (clamps) at whatever the trade actually
    achieved:
    - If the trade only ratcheted up to (say) milestone 1 before it fired,
      milestones_back=3 (or any value >= 1) still resolves to milestone 1's
      own level -- there's no earlier milestone to fall back to, so it
      stops there rather than reaching past it into entry_price.
    - If the trailing-stop mode is continuous rather than milestone-based
      (percent/atr/gain-capture -- see LastExit.milestone_events), there's
      no discrete milestone at all to walk back through, so
      milestones_back > 0 resolves to entry_price (Price) instead -- the
      one meaningful "earlier" reference that always exists, in or out of
      profit, milestone-based mode or not.

    A fixed stop-loss exit or a signal exit impose no restriction under this
    policy (use StopLossRecoveryReentryPolicy for the former)."""

    reentry_buffer_percent: float
    milestones_back: int = 0

    def __post_init__(self) -> None:
        if self.reentry_buffer_percent < 0:
            raise ValueError("reentry_buffer_percent must be >= 0")
        if self.milestones_back < 0:
            raise ValueError("milestones_back must be >= 0")

    def _baseline(self, last_exit: LastExit) -> float:
        if self.milestones_back == 0:
            return last_exit.stop_price
        if not last_exit.milestone_events:
            return last_exit.entry_price
        peak_milestone = last_exit.milestone_events[-1][1]
        target_milestone = peak_milestone - self.milestones_back
        # The highest recorded milestone at or below target_milestone --
        # milestones can (rarely) skip a number on a single bar that gaps
        # past more than one milestone at once (walk.py only records the
        # milestone actually observed each bar), so an exact match on
        # target_milestone isn't guaranteed to exist.
        candidates = [
            stop_level
            for _, milestone, stop_level, _ in last_exit.milestone_events
            if milestone <= target_milestone
        ]
        if candidates:
            return max(candidates)
        # milestones_back asked for more than the trade actually achieved --
        # saturates at the earliest milestone it DID reach, rather than
        # reaching past it into entry_price (which is reserved for the "no
        # milestones at all" case above).
        return last_exit.milestone_events[0][2]

    def allow_entry(self, symbol, t, last_exit, buy_trigger, bars) -> bool:
        if last_exit is None or last_exit.reason != "trailing_stop":
            return True
        threshold = self._baseline(last_exit) * (1 + self.reentry_buffer_percent / 100)
        return bars.closes.loc[t] >= threshold


def resolve_reentry_policy(
    name: str,
    cooldown_bars: int | None,
    reentry_buffer_percent: float | None,
    milestones_back: int = 0,
) -> ReentryPolicy:
    key = name.strip().lower()
    if key == "always":
        return AlwaysReentryPolicy()
    if key == "stop-loss-cooldown":
        if cooldown_bars is None:
            raise ValueError("--reentry-cooldown-bars is required when --reentry-policy is 'stop-loss-cooldown'")
        return StopLossCooldownReentryPolicy(cooldown_bars=cooldown_bars)
    if key == "trailing-stop-cooldown":
        if cooldown_bars is None:
            raise ValueError(
                "--reentry-cooldown-bars is required when --reentry-policy is 'trailing-stop-cooldown'"
            )
        return TrailingStopCooldownReentryPolicy(cooldown_bars=cooldown_bars)
    if key == "stop-loss-fresh-confirmation":
        return StopLossFreshConfirmationReentryPolicy()
    if key == "trailing-stop-fresh-confirmation":
        return TrailingStopFreshConfirmationReentryPolicy()
    if key == "stop-loss-recovery":
        if reentry_buffer_percent is None:
            raise ValueError(
                "--reentry-buffer-percent is required when --reentry-policy is 'stop-loss-recovery'"
            )
        return StopLossRecoveryReentryPolicy(reentry_buffer_percent=reentry_buffer_percent)
    if key == "trailing-stop-recovery":
        if reentry_buffer_percent is None:
            raise ValueError(
                "--reentry-buffer-percent is required when --reentry-policy is 'trailing-stop-recovery'"
            )
        return TrailingStopRecoveryReentryPolicy(
            reentry_buffer_percent=reentry_buffer_percent, milestones_back=milestones_back
        )
    raise ValueError(
        f"Unknown reentry policy '{name}'. Valid options: always, stop-loss-cooldown, trailing-stop-cooldown, "
        "stop-loss-fresh-confirmation, trailing-stop-fresh-confirmation, stop-loss-recovery, "
        "trailing-stop-recovery"
    )