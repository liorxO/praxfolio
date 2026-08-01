from __future__ import annotations

from datetime import datetime

import pandas as pd

from praxfolio.models import BarSeries
from praxfolio.strategies import BuyAndHoldStrategy, Strategy

from .benchmark import Benchmark
from .fees import CommissionSchedule, CompositeCommissionSchedule, RegulatorySellFees
from .fill_timing import FillTiming
from .metrics import compute_metrics
from .result import BacktestResult
from .trade_statistics import compute_trade_statistics
from .walk import walk


class BacktestEngine:
    """Runs a Strategy over a universe of symbols, plus one or more
    Benchmark comparisons (an equal-weight buy & hold of that same universe,
    and optionally external market-index symbols like SPY), all using the
    same initial_capital and commission schedule so the results are
    directly comparable."""

    def __init__(
        self,
        strategy: Strategy,
        strategy_name: str,
        commission: CommissionSchedule,
        commission_description: str,
        include_regulatory_fees: bool = True,
        fill_timing: FillTiming = FillTiming.CLOSE,
        allow_fractional_shares: bool = False,
        cash_yield_percent: float | None = None,
    ) -> None:
        self.strategy = strategy
        self.strategy_name = strategy_name
        self.commission = commission
        self.commission_description = commission_description
        self.include_regulatory_fees = include_regulatory_fees
        self.fill_timing = fill_timing
        self.allow_fractional_shares = allow_fractional_shares
        # Engine-level (not Strategy-level) since it's an account-wide
        # assumption about idle cash, not a trading rule -- applied
        # identically to the strategy's own walk AND every Buy & Hold
        # benchmark below, so a strategy that's frequently out of the
        # market isn't unfairly flattered against benchmarks that rarely
        # sit in cash at all.
        self.cash_yield_percent = cash_yield_percent

    def run(
        self,
        universe: dict[str, BarSeries],
        initial_capital: float = 100_000.0,
        benchmark_bars: dict[str, BarSeries] | None = None,
        display_start: pd.Timestamp | None = None,
    ) -> BacktestResult:
        """`universe` may include extra history before `display_start` purely
        to warm up the strategy's own rolling-window indicators (see
        Strategy.warmup_bars) -- signals/indicators are computed over the
        FULL bars passed in so they're already valid by `display_start`, but
        the walk itself and every display field below (price/ohlc/indicator
        lines) are trimmed back to `display_start` onward, so the warm-up
        period is never traded on and never shows up in the report. None
        (the default) uses `universe` as-is, unchanged from before.
        """
        if not universe:
            raise ValueError("BacktestEngine.run needs a non-empty universe")

        commission = (
            CompositeCommissionSchedule((self.commission, RegulatorySellFees()))
            if self.include_regulatory_fees
            else self.commission
        )

        strategy_equity, strategy_trades = walk(
            self.strategy, universe, commission, initial_capital, self.fill_timing,
            display_start=display_start, allow_fractional_shares=self.allow_fractional_shares,
            cash_yield_percent=self.cash_yield_percent,
        )

        # Recompute signals once more purely for display (price + indicator
        # lines) -- cheap vectorized work, and keeps `walk` focused on
        # accounting rather than also having to plumb display data back out.
        # prepare_universe re-run explicitly (not just relying on walk()'s own
        # internal call above, even though it's the same strategy/universe)
        # so this recompute is correct on its own, independent of walk()'s
        # internals -- see Strategy.prepare_universe.
        self.strategy.prepare_universe(universe)
        signals_by_symbol = {sym: self.strategy.generate_signals(bars) for sym, bars in universe.items()}
        price_by_symbol = {sym: bars.closes for sym, bars in universe.items()}
        ohlc_by_symbol = {sym: bars.df[["open", "high", "low", "close"]] for sym, bars in universe.items()}
        indicators_by_symbol = {sym: sig.indicators for sym, sig in signals_by_symbol.items()}
        secondary_indicators_by_symbol = {sym: sig.secondary_indicators for sym, sig in signals_by_symbol.items()}

        if display_start is not None:
            price_by_symbol = {sym: s.loc[display_start:] for sym, s in price_by_symbol.items()}
            ohlc_by_symbol = {sym: df.loc[display_start:] for sym, df in ohlc_by_symbol.items()}
            indicators_by_symbol = {
                sym: {name: line.loc[display_start:] for name, line in lines.items()}
                for sym, lines in indicators_by_symbol.items()
            }
            secondary_indicators_by_symbol = {
                sym: {name: line.loc[display_start:] for name, line in lines.items()}
                for sym, lines in secondary_indicators_by_symbol.items()
            }

        # BuyAndHoldStrategy buys on literally the first bar of whatever
        # BarSeries it's handed (see buy_and_hold.py) -- it has no concept of
        # display_start the way walk()'s calendar restriction does. If
        # `universe` includes warm-up rows before display_start, passing it
        # here as-is would make this benchmark "buy" on a warm-up date that
        # display_start's calendar restriction then excludes entirely,
        # silently producing zero trades (confirmed empirically). Trimming
        # back to display_start first sidesteps that -- this benchmark's own
        # bars then start exactly where the strategy's walk starts trading,
        # same as before warm-up existed.
        benchmark_universe = (
            {
                sym: BarSeries(symbol=bars.symbol, resolution=bars.resolution, df=bars.df.loc[display_start:])
                for sym, bars in universe.items()
            }
            if display_start is not None
            else universe
        )
        # ':' between the symbol list and "Buy & Hold" so a multi-symbol list
        # doesn't read as one more comma-joined item alongside it -- matters
        # even more once multiple benchmark labels get joined together
        # elsewhere (e.g. the Configuration table's Benchmarks row, which
        # joins with ';' for the same reason).
        benchmarks = [
            self._run_benchmark(
                f"{', '.join(universe.keys())}: Buy & Hold",
                benchmark_universe,
                commission,
                initial_capital,
                self.fill_timing,
                self.allow_fractional_shares,
                self.cash_yield_percent,
            )
        ]
        for symbol, bars in (benchmark_bars or {}).items():
            benchmarks.append(
                self._run_benchmark(
                    f"{symbol}: Buy & Hold", {symbol: bars}, commission, initial_capital,
                    self.fill_timing, self.allow_fractional_shares, self.cash_yield_percent,
                )
            )

        first = next(iter(universe.values()))
        return BacktestResult(
            symbols=list(universe.keys()),
            resolution=first.resolution,
            start=strategy_equity.index[0],
            end=strategy_equity.index[-1],
            initial_capital=initial_capital,
            strategy=self.strategy,
            strategy_name=self.strategy_name,
            fill_timing=self.fill_timing,
            commission_description=self.commission_description,
            include_regulatory_fees=self.include_regulatory_fees,
            cash_yield_percent=self.cash_yield_percent,
            strategy_equity=strategy_equity,
            strategy_returns=strategy_equity.pct_change().dropna(),
            strategy_metrics=compute_metrics(strategy_equity, strategy_trades),
            strategy_trade_statistics=compute_trade_statistics(strategy_trades),
            trades=strategy_trades,
            benchmarks=benchmarks,
            price_by_symbol=price_by_symbol,
            ohlc_by_symbol=ohlc_by_symbol,
            indicators_by_symbol=indicators_by_symbol,
            secondary_indicators_by_symbol=secondary_indicators_by_symbol,
            generated_at=datetime.now(),
        )

    def run_per_symbol(
        self,
        bars_by_symbol: dict[str, BarSeries],
        initial_capital: float = 100_000.0,
        benchmark_bars: dict[str, BarSeries] | None = None,
    ) -> dict[str, BacktestResult]:
        """Run the strategy independently on each symbol -- full
        initial_capital for each, not split across them -- for comparing how
        the same strategy performs across different underlyings, instead of
        blending them into one shared portfolio (that's what `run` does)."""
        return {
            symbol: self.run({symbol: bars}, initial_capital, benchmark_bars)
            for symbol, bars in bars_by_symbol.items()
        }

    @staticmethod
    def _run_benchmark(
        label: str,
        universe: dict[str, BarSeries],
        commission: CommissionSchedule,
        initial_capital: float,
        fill_timing: FillTiming,
        allow_fractional_shares: bool = False,
        cash_yield_percent: float | None = None,
    ) -> Benchmark:
        # No display_start param here (unlike the strategy's own walk()
        # call above) -- BuyAndHoldStrategy buys on literally the first bar
        # of whatever it's given, so its universe must already be trimmed to
        # the display window before reaching this point (see
        # benchmark_universe above), not restricted after the fact via
        # walk()'s calendar filter.
        equity, trades = walk(
            BuyAndHoldStrategy(), universe, commission, initial_capital, fill_timing,
            allow_fractional_shares=allow_fractional_shares, cash_yield_percent=cash_yield_percent,
        )
        return Benchmark(
            label=label,
            equity=equity,
            returns=equity.pct_change().dropna(),
            metrics=compute_metrics(equity, trades),
            trade_statistics=compute_trade_statistics(trades),
            trades=trades,
        )
