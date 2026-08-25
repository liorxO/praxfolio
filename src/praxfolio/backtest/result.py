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

    contribution_amount: float | None
    contribution_frequency: str | None
    # A periodic DCA deposit (e.g. $1,000 added on the first trading bar of
    # every month) -- None/None means no contributions, the default/
    # previous behavior of a single lump-sum initial_capital and nothing
    # more. Same engine-level reasoning as cash_yield_percent: applied
    # identically to the strategy's own equity curve and every Buy & Hold
    # benchmark, so "beats the benchmark" stays meaningful (see
    # BacktestEngine._run_benchmark). See Metrics.total_contributed for
    # the resulting total dollars deployed, and compute_metrics for how
    # total_return/cagr/sharpe/volatility all account for the mid-run cash
    # flow rather than reading it as organic performance.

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

    strategy_contributions: pd.Series
    # Same meaning as Benchmark.contributions -- per-bar contributed dollar
    # amount, aligned 1:1 with strategy_equity (0.0 on every non-
    # contribution bar, all-zero if contribution_amount/frequency above
    # are None). See Benchmark.contributions's own docstring for why the
    # Equity chart's Candles view needs this alongside the equity curve
    # itself, not just Metrics.total_contributed's single summary number.

    strategy_metrics: Metrics
    strategy_trade_statistics: TradeStatistics
    trades: list[Trade]

    benchmarks: list[Benchmark]

    price_by_symbol: dict[str, pd.Series]
    # Each traded symbol's own close-price series (bars.closes) -- split-
    # adjusted scale. Used for _equity_holdings_customdata's unrealized P&L
    # math (needs to stay scale-matched with Trade.entry_price, also
    # adjusted -- see trade.py), NOT for the price panel's own display,
    # which reads raw_price_by_symbol instead.

    raw_price_by_symbol: dict[str, pd.Series]
    # Same shape as price_by_symbol, on the raw/as-traded scale (bars.
    # raw_closes) -- what the price panel's Line trace actually plots. See
    # BarSeries.raw_closes for why the adjusted scale alone can read as
    # billions of dollars for a heavily reverse-split symbol.

    ohlc_by_symbol: dict[str, pd.DataFrame]
    # Each traded symbol's own open/high/low/close columns, on the raw/
    # as-traded scale (bars.raw_ohlc) -- for display only (the Price chart's
    # candlestick view + trade marker Y-positions), not consumed by the
    # walk. Same rows as raw_price_by_symbol, just the full OHLC instead of
    # close alone.

    indicators_by_symbol: dict[str, dict[str, pd.Series]]
    # Each traded symbol's named indicator lines from Strategy.generate_signals
    # (e.g. {"AAPL": {"SMA(150)": <series>}}), converted to the same raw/
    # as-traded scale as ohlc_by_symbol/raw_price_by_symbol above (see
    # BarSeries.to_raw) so they still overlay correctly on that now-raw
    # price panel -- whatever the strategy chose to expose for display;
    # empty per-symbol dict if it exposed none. Drawn sharing the price
    # panel's own $ y-axis -- only for lines already in the same units as
    # price (a moving average), never an oscillator.

    secondary_indicators_by_symbol: dict[str, dict[str, pd.Series]]
    # Same shape and origin as indicators_by_symbol (Signals.secondary_indicators),
    # but for oscillator-type lines on their own fixed [0, 100] right-hand axis
    # instead of sharing the price panel's $ scale (e.g. ComposerHolyGrailStrategy's
    # RSI) -- see Signals.secondary_indicators's own docstring.

    generated_at: datetime  # when this backtest was run, for report provenance
