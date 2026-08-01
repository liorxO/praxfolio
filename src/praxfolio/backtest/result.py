from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from praxfolio.models import Resolution
from praxfolio.strategies import Strategy

from .benchmark import Benchmark
from .fill_timing import FillTiming
from .metrics import Metrics
from .trade import Trade
from .trade_statistics import TradeStatistics


@dataclass
class BacktestResult:
    """A strategy run over a universe of symbols, plus one or more
    Benchmark comparisons computed with the same initial_capital (see
    Benchmark's docstring: the full starting capital is used for each
    benchmark too, not split between the strategy and its benchmarks)."""

    symbols: list[str]

    resolution: Resolution
    # The bar time resolution this backtest ran at -- daily ("1d"), hourly
    # ("1h"), 15-minute ("15m"), etc; see praxfolio.models.Resolution.
    # Controls how granular the strategy's signals and the sequential
    # walk's bar-by-bar loop are: a daily backtest evaluates and can trade
    # once per trading day, an intraday one every N minutes. Every symbol
    # in a single backtest shares the same resolution (each BarSeries you
    # fetch already carries its own resolution; this field just records it
    # here for display and filename purposes).

    start: pd.Timestamp
    end: pd.Timestamp

    initial_capital: float
    # Starting cash for the strategy's portfolio, in the same currency the
    # underlying price data is quoted in -- for YahooDataSource this is US
    # dollars for US-listed tickers (auto_adjust=True close prices are
    # already USD; this engine does no currency conversion anywhere). If a
    # non-USD symbol is ever backtested, initial_capital is implicitly in
    # whatever currency that symbol's prices are quoted in.

    strategy: Strategy
    strategy_name: str  # registry name, e.g. "sma-threshold"

    fill_timing: FillTiming
    # Which of the two execution-timing conventions (FillTiming.CLOSE or
    # FillTiming.NEXT_OPEN -- see fill_timing.py) this run used to turn a
    # confirmed signal into an actual fill. Recorded here so it's visible
    # in a saved/exported result without needing the original CLI
    # invocation around to know how it was configured.

    commission_description: str  # human-readable label of the fee schedule used, e.g. "IBKR Fixed"
    include_regulatory_fees: bool  # whether SEC/FINRA regulatory sell fees were layered on top

    cash_yield_percent: float | None
    # Annualized yield (e.g. 4.0 for 4%/year) that idle/uninvested cash
    # compounded at throughout the walk -- None means idle cash earned
    # nothing, the default/previous behavior. Engine-level, like
    # commission_description above, not a Strategy field: it's an
    # account-wide assumption, applied identically to the strategy's own
    # equity curve and every Buy & Hold benchmark (see BacktestEngine).

    strategy_equity: pd.Series
    # Total portfolio dollar value (cash + market value of open positions),
    # in initial_capital's currency, at every bar of the strategy's own
    # run -- same meaning as Benchmark.equity, just for the strategy
    # instead of a passive comparison. strategy_equity.iloc[-1] is the
    # final portfolio value at the end of the backtest.

    strategy_returns: pd.Series
    # Bar-over-bar percent change in strategy_equity (strategy_equity.pct_change())
    # -- same meaning as Benchmark.returns, needed for volatility-based
    # metrics like Sharpe, which require the sequence of period returns
    # rather than just the cumulative total.

    strategy_metrics: Metrics
    strategy_trade_statistics: TradeStatistics
    trades: list[Trade]

    benchmarks: list[Benchmark]

    price_by_symbol: dict[str, pd.Series]
    # Each traded symbol's own close-price series (bars.closes) -- for
    # display only (e.g. a price+indicator panel), not consumed by the walk.

    ohlc_by_symbol: dict[str, pd.DataFrame]
    # Each traded symbol's own open/high/low/close columns (bars.df[[...]])
    # -- for display only (the Price chart's candlestick view), not consumed
    # by the walk. Same rows as price_by_symbol, just the full OHLC instead
    # of close alone.

    indicators_by_symbol: dict[str, dict[str, pd.Series]]
    # Each traded symbol's named indicator lines from Strategy.generate_signals
    # (e.g. {"AAPL": {"SMA(150)": <series>}}) -- whatever the strategy chose
    # to expose for display; empty per-symbol dict if it exposed none. Drawn
    # sharing the price panel's own $ y-axis -- only for lines already in the
    # same units as price (a moving average), never an oscillator.

    secondary_indicators_by_symbol: dict[str, dict[str, pd.Series]]
    # Same shape and origin as indicators_by_symbol (Signals.secondary_indicators),
    # but for oscillator-type lines on their own fixed [0, 100] right-hand axis
    # instead of sharing the price panel's $ scale (e.g. ComposerHolyGrailStrategy's
    # RSI) -- see Signals.secondary_indicators's own docstring.

    generated_at: datetime  # when this backtest was run, for report provenance
