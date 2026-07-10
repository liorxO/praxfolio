from __future__ import annotations

from datetime import datetime

from quantcadence.models import BarSeries
from quantcadence.strategies import BuyAndHoldStrategy, Strategy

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
    ) -> None:
        self.strategy = strategy
        self.strategy_name = strategy_name
        self.commission = commission
        self.commission_description = commission_description
        self.include_regulatory_fees = include_regulatory_fees
        self.fill_timing = fill_timing

    def run(
        self,
        universe: dict[str, BarSeries],
        initial_capital: float = 100_000.0,
        benchmark_bars: dict[str, BarSeries] | None = None,
    ) -> BacktestResult:
        if not universe:
            raise ValueError("BacktestEngine.run needs a non-empty universe")

        commission = (
            CompositeCommissionSchedule((self.commission, RegulatorySellFees()))
            if self.include_regulatory_fees
            else self.commission
        )

        strategy_equity, strategy_trades = walk(
            self.strategy, universe, commission, initial_capital, self.fill_timing
        )

        # Recompute signals once more purely for display (price + indicator
        # lines) -- cheap vectorized work, and keeps `walk` focused on
        # accounting rather than also having to plumb display data back out.
        signals_by_symbol = {sym: self.strategy.generate_signals(bars) for sym, bars in universe.items()}
        price_by_symbol = {sym: bars.closes for sym, bars in universe.items()}
        indicators_by_symbol = {sym: sig.indicators for sym, sig in signals_by_symbol.items()}

        benchmarks = [
            self._run_benchmark(
                f"{', '.join(universe.keys())}, Buy & Hold", universe, commission, initial_capital, self.fill_timing
            )
        ]
        for symbol, bars in (benchmark_bars or {}).items():
            benchmarks.append(
                self._run_benchmark(
                    f"{symbol}, Buy & Hold", {symbol: bars}, commission, initial_capital, self.fill_timing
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
            strategy_equity=strategy_equity,
            strategy_returns=strategy_equity.pct_change().dropna(),
            strategy_metrics=compute_metrics(strategy_equity, strategy_trades),
            strategy_trade_statistics=compute_trade_statistics(strategy_trades),
            trades=strategy_trades,
            benchmarks=benchmarks,
            price_by_symbol=price_by_symbol,
            indicators_by_symbol=indicators_by_symbol,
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
    ) -> Benchmark:
        equity, trades = walk(BuyAndHoldStrategy(), universe, commission, initial_capital, fill_timing)
        return Benchmark(
            label=label,
            equity=equity,
            returns=equity.pct_change().dropna(),
            metrics=compute_metrics(equity, trades),
            trade_statistics=compute_trade_statistics(trades),
            trades=trades,
        )
