from __future__ import annotations

from datetime import datetime

import pandas as pd

from praxfolio.models import BarSeries
from praxfolio.strategies import BuyAndHoldStrategy, Strategy

from .benchmark import Benchmark, BenchmarkSpec
from .fees import CommissionSchedule, CompositeCommissionSchedule, RegulatorySellFees
from .fill_timing import FillTiming
from .metrics import compute_metrics
from .result import BacktestResult
from .trade_statistics import compute_trade_statistics
from .walk import walk


class BacktestEngine:
    """Runs a Strategy over a universe of symbols, plus zero or more
    Benchmark comparisons (opt-in via run()'s benchmark_specs, see
    parse_benchmark_spec in benchmark.py) -- an equal-weight buy & hold of
    that same universe, external market-index symbols like SPY, custom
    multi-symbol baskets, and/or the SAME strategy run against a different
    symbol/basket instead of just holding it -- all using the same
    initial_capital and commission schedule so the results are directly
    comparable."""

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
        contribution_amount: float | None = None,
        contribution_frequency: str | None = None,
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
        # Same engine-level reasoning as cash_yield_percent above -- a
        # periodic DCA deposit is an account-wide assumption, applied
        # identically to the strategy's own walk AND every Buy & Hold
        # benchmark (see _run_benchmark), so "beats the benchmark" stays a
        # fair comparison instead of the strategy looking artificially
        # better purely because it received new capital the benchmark
        # never did.
        self.contribution_amount = contribution_amount
        self.contribution_frequency = contribution_frequency

    def run(
        self,
        universe: dict[str, BarSeries],
        initial_capital: float = 100_000.0,
        benchmark_bars: dict[str, BarSeries] | None = None,
        benchmark_specs: list[BenchmarkSpec] | None = None,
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

        benchmark_specs: the parsed `benchmarks` list (see
        parse_benchmark_spec in benchmark.py) -- each entry becomes one
        result.benchmarks row, either a same-universe or external buy & hold
        (spec.symbols is None or a real ticker/basket, mode="buy-and-hold"),
        or the strategy's own rules run against a different symbol/basket
        (mode="strategy"). Empty/None means no benchmarks at all -- opt-in,
        not automatic, for every kind. `benchmark_bars` is the pool of
        already-fetched external symbol data a spec's symbols draw from (for
        mode="strategy" specs, these need the SAME warmup treatment as
        `universe` -- see cli.py's _fetch_universe); spec.symbols=None draws
        from `universe` itself instead, needing no separate entry here.
        """
        if not universe:
            raise ValueError("BacktestEngine.run needs a non-empty universe")

        commission = (
            CompositeCommissionSchedule((self.commission, RegulatorySellFees()))
            if self.include_regulatory_fees
            else self.commission
        )

        strategy_equity, strategy_trades, strategy_contributions = walk(
            self.strategy, universe, commission, initial_capital, self.fill_timing,
            display_start=display_start, allow_fractional_shares=self.allow_fractional_shares,
            cash_yield_percent=self.cash_yield_percent,
            contribution_amount=self.contribution_amount, contribution_frequency=self.contribution_frequency,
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
        # price_by_symbol stays on the split-adjusted scale -- it's also the
        # series _equity_holdings_customdata marks an OPEN position's
        # unrealized P&L against, which needs to stay scale-matched with
        # Trade.entry_price (also adjusted, see trade.py) for that math to
        # stay correct. raw_price_by_symbol is the as-traded equivalent,
        # purely for the price panel's own Line-trace display -- see
        # BarSeries.raw_closes for why the adjusted scale alone can look
        # like billions of dollars for a heavily reverse-split symbol.
        price_by_symbol = {sym: bars.closes for sym, bars in universe.items()}
        raw_price_by_symbol = {sym: bars.raw_closes for sym, bars in universe.items()}
        ohlc_by_symbol = {sym: bars.raw_ohlc for sym, bars in universe.items()}
        # Only sig.indicators (the price-panel/row-1 overlays, e.g. an SMA)
        # get converted -- they sit on the SAME axis as the now-raw price
        # line/candlestick above, via BarSeries.to_raw's per-bar conversion
        # (exact, not an approximation -- see its own docstring).
        # sig.secondary_indicators (row-2 oscillators like RSI) are NOT
        # dollar-denominated at all and must stay untouched.
        indicators_by_symbol = {
            sym: {name: universe[sym].to_raw(line) for name, line in sig.indicators.items()}
            for sym, sig in signals_by_symbol.items()
        }
        secondary_indicators_by_symbol = {sym: sig.secondary_indicators for sym, sig in signals_by_symbol.items()}

        if display_start is not None:
            price_by_symbol = {sym: s.loc[display_start:] for sym, s in price_by_symbol.items()}
            raw_price_by_symbol = {sym: s.loc[display_start:] for sym, s in raw_price_by_symbol.items()}
            ohlc_by_symbol = {sym: df.loc[display_start:] for sym, df in ohlc_by_symbol.items()}
            indicators_by_symbol = {
                sym: {name: line.loc[display_start:] for name, line in lines.items()}
                for sym, lines in indicators_by_symbol.items()
            }
            secondary_indicators_by_symbol = {
                sym: {name: line.loc[display_start:] for name, line in lines.items()}
                for sym, lines in secondary_indicators_by_symbol.items()
            }

        # ':' between the symbol list and the mode label ("Buy & Hold" or the
        # strategy name) so a multi-symbol list doesn't read as one more
        # comma-joined item alongside it -- matters even more once multiple
        # benchmark labels get joined together elsewhere (e.g. the
        # Configuration table's Benchmarks row, which joins with ';' for the
        # same reason).
        # A spec's symbol can be EITHER a fetched external one (benchmark_bars)
        # OR one already being traded (universe) -- cli.py's _fetch_universe
        # skips re-fetching a benchmark symbol that's already in the traded
        # universe, so this pool covers both without assuming which one a
        # given spec symbol lives in.
        benchmark_symbol_pool = {**(benchmark_bars or {}), **universe}
        benchmarks = []
        for spec in benchmark_specs or []:
            if spec.symbols is None:
                # BuyAndHoldStrategy buys on literally the first bar of
                # whatever BarSeries it's handed (see buy_and_hold.py) -- it
                # has no concept of display_start the way walk()'s calendar
                # restriction does. If `universe` includes warm-up rows
                # before display_start, passing it here as-is would make
                # this benchmark "buy" on a warm-up date that
                # display_start's calendar restriction then excludes
                # entirely, silently producing zero trades (confirmed
                # empirically). Trimming back to display_start first
                # sidesteps that -- this benchmark's own bars then start
                # exactly where the strategy's walk starts trading, same as
                # before warm-up existed.
                spec_universe = (
                    {
                        sym: BarSeries(symbol=bars.symbol, resolution=bars.resolution, df=bars.df.loc[display_start:])
                        for sym, bars in universe.items()
                    }
                    if display_start is not None
                    else universe
                )
                benchmarks.append(
                    self._run_benchmark(
                        f"{', '.join(universe.keys())}: Buy & Hold", spec_universe, commission, initial_capital,
                        self.fill_timing, self.allow_fractional_shares, self.cash_yield_percent,
                        self.contribution_amount, self.contribution_frequency,
                        is_same_universe=True,
                    )
                )
                continue
            spec_bars = {sym: benchmark_symbol_pool[sym] for sym in spec.symbols}
            label_symbols = ", ".join(spec.symbols)
            if spec.mode == "strategy":
                # Unlike buy-and-hold above, this DOES need display_start
                # passed through (not a pre-trim) -- spec_bars here is
                # already warmup-extended the same way `universe` is (see
                # cli.py's _fetch_universe), so the real strategy's own
                # indicators need that pre-display_start history to be
                # valid from day 1, exactly like the strategy's own walk
                # above.
                benchmarks.append(
                    self._run_benchmark(
                        f"{label_symbols}: {self.strategy_name}", spec_bars, commission, initial_capital,
                        self.fill_timing, self.allow_fractional_shares, self.cash_yield_percent,
                        self.contribution_amount, self.contribution_frequency,
                        mode="strategy", display_start=display_start,
                    )
                )
            else:
                trimmed = (
                    {
                        sym: BarSeries(symbol=bars.symbol, resolution=bars.resolution, df=bars.df.loc[display_start:])
                        for sym, bars in spec_bars.items()
                    }
                    if display_start is not None
                    else spec_bars
                )
                benchmarks.append(
                    self._run_benchmark(
                        f"{label_symbols}: Buy & Hold", trimmed, commission, initial_capital,
                        self.fill_timing, self.allow_fractional_shares, self.cash_yield_percent,
                        self.contribution_amount, self.contribution_frequency,
                    )
                )

        if self.contribution_amount:
            # "What would this SAME run have looked like without the
            # periodic deposits" -- answers "is my return actually coming
            # from the strategy, or mostly from the money I kept adding,"
            # which total_return/cagr alone (even money-weighted) can't
            # separate on their own. Same universe/display_start/strategy
            # as the run above, just contribution_amount/frequency omitted
            # from this one walk() call -- everything else identical, so
            # the two equity curves are a true apples-to-apples overlay.
            # Built as a Benchmark (not a new BacktestResult field) so it
            # gets the equity-chart line and stats-table column every other
            # comparison already gets for free; mode="no-contribution" (not
            # "buy-and-hold"/"strategy") so it never gets picked up by the
            # header's own "vs benchmark" headline logic (see equity.py),
            # which should stay about a real passive/market comparison.
            equity_no_contrib, trades_no_contrib, contributions_no_contrib = walk(
                self.strategy, universe, commission, initial_capital, self.fill_timing,
                display_start=display_start, allow_fractional_shares=self.allow_fractional_shares,
                cash_yield_percent=self.cash_yield_percent,
            )
            benchmarks.append(Benchmark(
                label="Strategy (No Contribution)",
                equity=equity_no_contrib,
                returns=equity_no_contrib.pct_change().dropna(),
                metrics=compute_metrics(equity_no_contrib, trades_no_contrib),
                trade_statistics=compute_trade_statistics(trades_no_contrib),
                trades=trades_no_contrib,
                contributions=contributions_no_contrib,
                is_same_universe=False,
                mode="no-contribution",
            ))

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
            contribution_amount=self.contribution_amount,
            contribution_frequency=self.contribution_frequency,
            strategy_equity=strategy_equity,
            strategy_returns=strategy_equity.pct_change().dropna(),
            strategy_contributions=strategy_contributions,
            strategy_metrics=compute_metrics(strategy_equity, strategy_trades, strategy_contributions),
            strategy_trade_statistics=compute_trade_statistics(strategy_trades),
            trades=strategy_trades,
            benchmarks=benchmarks,
            price_by_symbol=price_by_symbol,
            raw_price_by_symbol=raw_price_by_symbol,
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
        benchmark_specs: list[BenchmarkSpec] | None = None,
    ) -> dict[str, BacktestResult]:
        """Run the strategy independently on each symbol -- full
        initial_capital for each, not split across them -- for comparing how
        the same strategy performs across different underlyings, instead of
        blending them into one shared portfolio (that's what `run` does)."""
        return {
            symbol: self.run({symbol: bars}, initial_capital, benchmark_bars, benchmark_specs)
            for symbol, bars in bars_by_symbol.items()
        }

    def _run_benchmark(
        self,
        label: str,
        universe: dict[str, BarSeries],
        commission: CommissionSchedule,
        initial_capital: float,
        fill_timing: FillTiming,
        allow_fractional_shares: bool = False,
        cash_yield_percent: float | None = None,
        contribution_amount: float | None = None,
        contribution_frequency: str | None = None,
        is_same_universe: bool = False,
        mode: str = "buy-and-hold",
        display_start: pd.Timestamp | None = None,
    ) -> Benchmark:
        if mode == "strategy":
            # The SAME active strategy, not BuyAndHoldStrategy -- unlike the
            # buy-and-hold branch below, `universe` here is expected to
            # already be warmup-extended (see cli.py's _fetch_universe),
            # and display_start is passed straight through to walk() rather
            # than pre-trimming, exactly mirroring the strategy's own walk()
            # call in run() above -- a real strategy's indicators need that
            # pre-display_start history to be valid from day 1.
            equity, trades, contributions = walk(
                self.strategy, universe, commission, initial_capital, fill_timing,
                display_start=display_start, allow_fractional_shares=allow_fractional_shares,
                cash_yield_percent=cash_yield_percent,
                contribution_amount=contribution_amount, contribution_frequency=contribution_frequency,
            )
        else:
            # No display_start param here -- BuyAndHoldStrategy buys on
            # literally the first bar of whatever it's given, so its
            # universe must already be trimmed to the display window before
            # reaching this point (see run()'s own trimming above), not
            # restricted after the fact via walk()'s calendar filter.
            # contribution_frequency is passed to BuyAndHoldStrategy itself
            # (not just walk()) so its OWN generate_signals re-fires a buy
            # trigger on each contribution date -- see its docstring on why
            # a passive buy-and-hold otherwise leaves contributed cash idle
            # forever instead of buying more shares with it.
            equity, trades, contributions = walk(
                BuyAndHoldStrategy(contribution_frequency=contribution_frequency),
                universe, commission, initial_capital, fill_timing,
                allow_fractional_shares=allow_fractional_shares, cash_yield_percent=cash_yield_percent,
                contribution_amount=contribution_amount, contribution_frequency=contribution_frequency,
            )
        return Benchmark(
            label=label,
            equity=equity,
            returns=equity.pct_change().dropna(),
            metrics=compute_metrics(equity, trades, contributions),
            trade_statistics=compute_trade_statistics(trades),
            trades=trades,
            contributions=contributions,
            is_same_universe=is_same_universe,
            mode=mode,
        )
