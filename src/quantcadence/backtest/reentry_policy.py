from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from quantcadence.models import BarSeries


@dataclass(frozen=True)
class LastExit:
    """A symbol's most recent closed trade's exit date + reason, remembered
    by walk() after a position closes so a ReentryPolicy can react to it on
    later entry checks for that symbol."""

    date: pd.Timestamp
    reason: Literal["signal", "stop_loss", "trailing_stop"]


class ReentryPolicy(ABC):
    """Gates a fresh entry for a symbol that's not currently open, given
    that symbol's most recent exit (if any). Engine-owned like
    Strategy.stop_loss_percent/trailing_stop; checked in walk.py's entries
    loop alongside (not instead of) buy_trigger."""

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


def resolve_reentry_policy(name: str, cooldown_bars: int | None) -> ReentryPolicy:
    key = name.strip().lower()
    if key == "always":
        return AlwaysReentryPolicy()
    if key == "cooldown":
        if cooldown_bars is None:
            raise ValueError("--reentry-cooldown-bars is required when --reentry-policy is 'cooldown'")
        return CooldownReentryPolicy(cooldown_bars=cooldown_bars)
    if key == "fresh-confirmation":
        return FreshConfirmationReentryPolicy()
    raise ValueError(f"Unknown reentry policy '{name}'. Valid options: always, cooldown, fresh-confirmation")