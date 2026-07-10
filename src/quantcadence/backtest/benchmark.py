from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .metrics import Metrics
from .trade import Trade
from .trade_statistics import TradeStatistics


@dataclass
class Benchmark:
    """One passive comparison line to judge the strategy against, using the
    SAME initial_capital as the strategy's own run (not a split/divided
    fraction of it) -- e.g. "$100,000 traded across your stock list" is
    compared against "$100,000 in SPY buy & hold," not $100,000 split
    between them.

    Two kinds of Benchmark appear in a BacktestResult:

    - "<symbols>, Buy & Hold": what would have happened if, instead of
      running the strategy's actual buy/sell rules, you had simply bought
      every symbol in the requested universe on day one (splitting capital
      equally across them) and never sold, holding to the end of the
      window. No market timing, no signals -- pure passive exposure to the
      same tickers. It's computed by running the exact same walk machinery
      as the strategy, just with BuyAndHoldStrategy() (buy on bar 1, never
      sell) in place of the real strategy, over the SAME symbols. It
      answers: "was running this strategy worth it, versus just buying
      these same stocks and doing nothing?"
    - A market-index benchmark (e.g. "SPY, Buy & Hold"): the same buy-and-hold idea,
      but over ONE external symbol outside the traded universe, standing in
      for "the market" as a whole. It answers the more standard question:
      "did this strategy beat the market at all?" Computed the same way,
      with a single-symbol universe of {benchmark_symbol: its bars} and the
      full initial_capital (equal-weight of N=1 symbol is just "100% in
      that symbol") -- the same trick that makes a single stock's own
      buy & hold and an N-stock buy & hold both just calls to the same walk.

    Every field below is standard output of BacktestEngine's own walk, so a
    Benchmark and the strategy's own result are directly comparable --
    same fields, same units, same math.
    """

    label: str  # "<symbols>, Buy & Hold", e.g. "AAPL, Buy & Hold" or "SPY, Buy & Hold"

    equity: pd.Series
    # Total portfolio DOLLAR VALUE (cash + market value of any open
    # positions) at each bar -- literally "what your account balance would
    # read" over time. Starts at initial_capital (e.g. $100,000) and moves
    # as positions gain/lose value. This is the line plotted on the chart;
    # equity.iloc[-1] is the final portfolio value at the end of the run.

    returns: pd.Series
    # Bar-over-bar PERCENT CHANGE in equity (equity.pct_change()) -- e.g. if
    # equity went from $100,000 to $101,000 in one day, that day's return
    # is +1%. Needed (not just the equity curve itself) to measure
    # volatility for risk-adjusted metrics like Sharpe, which require the
    # sequence of period returns, not just the cumulative total.

    metrics: Metrics
    # Equity-curve summary stats: total_return (overall % growth),
    # cagr (Compound Annual Growth Rate -- the constant annual growth rate
    # that would produce the same total return, so backtests of different
    # lengths can be compared on equal footing), sharpe (return earned per
    # unit of volatility/risk taken -- higher means steadier gains, not
    # just bigger ones), max_drawdown (the worst peak-to-trough decline the
    # equity curve ever experienced -- "how bad did it get before
    # recovering"), and total_fees_paid (dollars spent on commissions).

    trade_statistics: TradeStatistics
    # Trade-quality summary (win rate, profit factor, etc. -- see
    # trade_statistics.py for full explanations of each field). For a
    # buy-and-hold benchmark this is usually trivial (one trade per symbol,
    # never closed), but computed the same way for consistency.

    trades: list[Trade]
