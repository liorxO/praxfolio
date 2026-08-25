from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from .trade import Trade


@dataclass
class Metrics:
    """Equity-curve-based performance stats. Trade-count/quality stats
    (win rate, profit factor, etc.) live in TradeStatistics instead --
    kept separate so this stays purely a function of the equity curve."""

    total_return: float
    # Money-weighted: (equity.iloc[-1] - total_contributed) / total_contributed
    # -- growth as a fraction of every dollar that was EVER put in (the
    # initial lump sum plus every periodic contribution since, see
    # total_contributed below), not just equity.iloc[0]. With no
    # contributions configured, total_contributed == equity.iloc[0] and this
    # is identical to the old plain equity.iloc[-1]/equity.iloc[0] - 1.0
    # formula -- contributions only ever generalize it, never change it for
    # a run that doesn't use them.
    cagr: float
    # Money-weighted (XIRR): the constant annualized rate that discounts
    # every cash flow -- the initial lump sum, each periodic contribution,
    # and the final equity value -- to a net present value of zero (see
    # _xirr). This is what "CAGR" HAS to mean once money arrives at
    # different times: a naive (final/initial)**(1/years) - 1 silently
    # overstates performance once contributions exist, since it credits
    # the strategy for growth that was actually just newly-deposited
    # capital. With no contributions, XIRR's 2-cash-flow case reduces to
    # the exact same formula as before -- verified: solving
    # -P0 + Pn/(1+r)^years = 0 gives r = (Pn/P0)^(1/years) - 1, identically.
    sharpe: float
    volatility: float
    # Annualized standard deviation of the equity curve's own bar-over-bar
    # returns -- the exact same quantity that's already Sharpe's own
    # denominator, just surfaced on its own instead of only living inside
    # that ratio. Lets return and risk be read side by side, e.g. explaining
    # why a 3x-leveraged instrument's Sharpe can land close to its
    # unleveraged counterpart's (both return AND volatility scale up
    # together, roughly preserving the ratio) instead of that only being
    # visible by re-deriving std by hand. NaN under the same conditions
    # sharpe is (< 2 bars of history, or a perfectly flat equity curve).
    #
    # Computed net of each bar's own contribution (see compute_metrics) --
    # a $1,000 deposit landing on an otherwise-flat $100,000 account reads
    # as a real +1% "return" under a naive equity.pct_change(), which has
    # nothing to do with the strategy's actual risk/return behavior and
    # would inflate/deflate both of these every time a contribution lands.
    max_drawdown: float
    total_fees_paid: float

    total_contributed: float
    # Every dollar this run ever started or was funded with: initial_capital
    # plus the sum of every periodic contribution since (equal to just
    # equity.iloc[0], the previous/still-default behavior, when no
    # contributions are configured) -- the denominator total_return is
    # measured against, and what a report should show alongside it so
    # "how much did this grow" and "how much was ever put in" are never
    # conflated.


def _xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    """The constant annualized rate r solving sum(amount / (1+r)^years) = 0
    across `cashflows` (years measured from the first cash flow's own
    date) -- the standard money-weighted-return solve, done here via plain
    bisection (monotonic in r for the invest-then-withdraw cashflow shapes
    this module ever builds) rather than pulling in scipy for one solver.
    NaN if no sign change is found in the search range (e.g. a total loss
    so complete no rate reconciles the flows)."""
    t0 = cashflows[0][0]
    years = [(d - t0).days / 365.25 for d, _ in cashflows]
    amounts = [a for _, a in cashflows]

    def npv(rate: float) -> float:
        return sum(a / (1 + rate) ** y for a, y in zip(amounts, years))

    lo, hi = -0.9999, 100.0
    npv_lo, npv_hi = npv(lo), npv(hi)
    if npv_lo == 0:
        return lo
    if npv_hi == 0:
        return hi
    if (npv_lo > 0) == (npv_hi > 0):
        return float("nan")
    for _ in range(100):
        mid = (lo + hi) / 2
        npv_mid = npv(mid)
        if npv_mid == 0:
            return mid
        if (npv_mid > 0) == (npv_lo > 0):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def compute_metrics(equity: pd.Series, trades: list[Trade], contributions: pd.Series | None = None) -> Metrics:
    """Resolution-agnostic performance metrics: annualization factors are
    derived from actual elapsed calendar time and bar count, never a
    hardcoded trading-days assumption.

    contributions: per-bar contributed dollar amounts aligned 1:1 with
    `equity` (0.0 on every non-contribution bar) -- see walk()'s own
    return value. None (the default) is exactly equivalent to an
    all-zero series: every formula below reduces to its pre-contribution
    form, so a caller with no contribution feature in play needs no
    changes at all.
    """
    if contributions is None:
        contributions = pd.Series(0.0, index=equity.index)

    total_contributed = equity.iloc[0] + contributions.sum()
    # Net of each bar's own contribution -- see Metrics.volatility's own
    # docstring for why a raw equity.pct_change() would otherwise read a
    # deposit as a fake return spike.
    previous_equity = equity.shift(1)
    returns = ((equity - contributions) / previous_equity - 1.0).dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25

    total_return = (equity.iloc[-1] - total_contributed) / total_contributed
    cagr = float("nan")
    sharpe = float("nan")
    volatility = float("nan")
    if years > 0:
        cashflows = [(equity.index[0], -equity.iloc[0])]
        cashflows += [(d, -amount) for d, amount in contributions.items() if amount]
        cashflows.append((equity.index[-1], equity.iloc[-1]))
        cagr = _xirr(cashflows)
        periods_per_year = len(returns) / years
        std = returns.std()
        if std:
            volatility = std * math.sqrt(periods_per_year)
            sharpe = (returns.mean() / std) * math.sqrt(periods_per_year)

    max_drawdown = (equity / equity.cummax() - 1.0).min()
    total_fees_paid = sum(t.entry_commission for t in trades) + sum(t.exit_commission or 0.0 for t in trades)

    return Metrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe,
        volatility=volatility,
        max_drawdown=max_drawdown,
        total_fees_paid=total_fees_paid,
        total_contributed=total_contributed,
    )
