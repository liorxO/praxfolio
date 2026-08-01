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
    cagr: float
    sharpe: float
    max_drawdown: float
    total_fees_paid: float


def compute_metrics(equity: pd.Series, trades: list[Trade]) -> Metrics:
    """Resolution-agnostic performance metrics: annualization factors are
    derived from actual elapsed calendar time and bar count, never a
    hardcoded trading-days assumption.
    """
    returns = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25

    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    cagr = float("nan")
    sharpe = float("nan")
    if years > 0:
        cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0
        periods_per_year = len(returns) / years
        std = returns.std()
        if std:
            sharpe = (returns.mean() / std) * math.sqrt(periods_per_year)

    max_drawdown = (equity / equity.cummax() - 1.0).min()
    total_fees_paid = sum(t.entry_commission for t in trades) + sum(t.exit_commission or 0.0 for t in trades)

    return Metrics(
        total_return=total_return,
        cagr=cagr,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        total_fees_paid=total_fees_paid,
    )
