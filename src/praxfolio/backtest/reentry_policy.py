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
    # regardless of reason. Only StopRecoveryReentryPolicy reads this, as
    # the recovery baseline for a "stop_loss" (first-stage) exit
    # specifically -- see that class.
    entry_price: float
    # The fixed stop-loss or trailing-stop LEVEL that was actually breached
    # to cause this exit (whichever of the two was tighter, if both were
    # configured -- see walk.py's exits loop) -- None for a "signal" exit,
    # which has no such level. Only StopRecoveryReentryPolicy reads this;
    # the other policies only care about `reason`/`date`.
    stop_price: float | None = None


class ReentryPolicy(ABC):
    """Gates a fresh entry for a symbol that's not currently open, given
    that symbol's most recent exit (if any). Engine-owned like
    Strategy.entry_stop_loss_percent/trailing_stop; checked in walk.py's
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
class CooldownReentryPolicy(ReentryPolicy):
    """Blocks re-entry for cooldown_bars bars after a trailing-stop exit
    specifically -- a signal exit or fixed stop-loss exit imposes none."""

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
class FreshConfirmationReentryPolicy(ReentryPolicy):
    """After a trailing-stop exit, requires buy_trigger to have gone False
    at least once (from the exit bar up to, but excluding, `t`) before
    allowing a new entry -- rejects riding the same still-true trigger that
    was active through the exit. A signal or fixed stop-loss exit imposes no
    such restriction."""

    def allow_entry(self, symbol, t, last_exit, buy_trigger, bars) -> bool:
        if last_exit is None or last_exit.reason != "trailing_stop":
            return True
        idx = bars.df.index
        window = buy_trigger.iloc[idx.get_loc(last_exit.date) : idx.get_loc(t)]
        return bool((~window).any())


@dataclass
class StopRecoveryReentryPolicy(ReentryPolicy):
    """After a stop-triggered exit (fixed stop-loss OR trailing stop --
    unlike Cooldown/FreshConfirmation above, both count here, not just
    trailing_stop), blocks re-entry until price closes at least
    recovery_percent above a recovery baseline -- a real price-based
    confirmation that the stop-out was noise rather than another attempt at
    the same level right into a whipsaw. A signal exit (no stop level at
    all) imposes no restriction, same as the other policies.

    The baseline itself depends on which stage the stop fired at:
    - "stop_loss" (the FIRST stage, active from the moment of entry): the
      fixed stop's level is set purely by risk tolerance (e.g. "5% below
      entry"), not by any market structure, so recovery is measured off the
      original BUYING price (entry_price) instead -- a stricter bar than
      just clearing the stop level itself.
    - "trailing_stop" (only ever reached after that first stage, once the
      stop has already ratcheted up on a favorable move): that level DOES
      reflect real recent price structure, so recovery stays measured off
      the stop level itself.
    """

    recovery_percent: float

    def __post_init__(self) -> None:
        # 0 is a real, meaningful setting here (not a degenerate no-op like
        # it would be for e.g. PercentTrailingStop.percent) -- it just means
        # "must close back AT OR ABOVE the baseline, no extra buffer above
        # it." Only negative is rejected: that would allow re-entry while
        # price is still below the level it got stopped out at, which
        # defeats the point of a RECOVERY confirmation.
        if self.recovery_percent < 0:
            raise ValueError("recovery_percent must be >= 0")

    def allow_entry(self, symbol, t, last_exit, buy_trigger, bars) -> bool:
        if last_exit is None or last_exit.stop_price is None:
            return True
        base = last_exit.entry_price if last_exit.reason == "stop_loss" else last_exit.stop_price
        threshold = base * (1 + self.recovery_percent / 100)
        return bars.closes.loc[t] >= threshold


def resolve_reentry_policy(name: str, cooldown_bars: int | None, recovery_percent: float | None) -> ReentryPolicy:
    key = name.strip().lower()
    if key == "always":
        return AlwaysReentryPolicy()
    if key == "cooldown":
        if cooldown_bars is None:
            raise ValueError("--reentry-cooldown-bars is required when --reentry-policy is 'cooldown'")
        return CooldownReentryPolicy(cooldown_bars=cooldown_bars)
    if key == "fresh-confirmation":
        return FreshConfirmationReentryPolicy()
    if key == "stop-recovery":
        if recovery_percent is None:
            raise ValueError("--reentry-recovery-percent is required when --reentry-policy is 'stop-recovery'")
        return StopRecoveryReentryPolicy(recovery_percent=recovery_percent)
    raise ValueError(
        f"Unknown reentry policy '{name}'. Valid options: always, cooldown, fresh-confirmation, stop-recovery"
    )