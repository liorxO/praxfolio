from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import count

import pandas as pd

from praxfolio.models import BarSeries
from praxfolio.strategies import Signals, Strategy

from .fees import CommissionSchedule
from .fill_timing import FillTiming
from .reentry_policy import LastExit
from .trade import Trade


def _apply_fill_timing(signals: Signals, bars: BarSeries, timing: FillTiming):
    """Returns (buy_trigger, sell_trigger, buy_reason, sell_reason, fill_price)."""
    if timing is FillTiming.CLOSE:
        return signals.buy_trigger, signals.sell_trigger, signals.buy_reason, signals.sell_reason, bars.closes
    # NEXT_OPEN: shift triggers (and their reason strings, same index alignment)
    # forward one bar, fill at that bar's open. A trigger on the LAST bar has
    # nowhere to shift into and is dropped -- correctly modeling "no execution
    # possible within this window."
    buy = signals.buy_trigger.shift(1, fill_value=False)
    sell = signals.sell_trigger.shift(1, fill_value=False)
    buy_reason = signals.buy_reason.shift(1)
    sell_reason = signals.sell_reason.shift(1)
    return buy, sell, buy_reason, sell_reason, bars.df["open"]


@dataclass
class _OpenPosition:
    """Internal bookkeeping for a still-open Trade: a reference to the same
    Trade object recorded in the walk's `trades` list (mutated in place at
    exit, never duplicated) plus the running best/worst mark price needed
    for MFE/MAE."""

    trade: Trade
    best_price: float
    worst_price: float
    steps_seen: int = 0  # highest TrailingStop.current_step() logged so far (see trade.step_events)


def walk(
    strategy: Strategy,
    universe: dict[str, BarSeries],
    commission_schedule: CommissionSchedule,
    initial_capital: float,
    fill_timing: FillTiming,
    display_start: pd.Timestamp | None = None,
    allow_fractional_shares: bool = False,
    cash_yield_percent: float | None = None,
) -> tuple[pd.Series, list[Trade]]:
    """Sequential bar-by-bar walk: long-only, shared cash pool, fee-accurate
    compounding equity curve. Each entry's budget is
    strategy.position_size_fraction(n) of equity_now (1/n, equal-weight
    across up to n concurrently-held symbols, by default -- see that
    method's own docstring for the one existing exception, a rotation
    strategy that holds at most one symbol at a time).

    Each Trade is created once, at entry, and mutated in place at exit --
    never appended twice for the same round trip, so len(trades) and
    per-trade stats aren't double-counted for closed trades relative to
    still-open ones.

    `universe` may include extra history before `display_start` purely to
    warm up rolling-window indicators (see Strategy.warmup_bars) --
    generate_signals()/trailing_stop.reference_series() run over the FULL
    bars passed in, but the walk itself (and the returned equity curve)
    only covers dates >= display_start when it's given, so warm-up bars are
    never traded on and never appear in the output. None (the default)
    walks every bar in `universe`, unchanged from before.

    allow_fractional_shares=False (the default) floors every entry's share
    count to a whole number, matching how a real brokerage fills a plain
    market order -- spend is recomputed from the floored share count (never
    the full 1/N budget) so cash/equity stay exactly reconciled. Whichever
    symbol's price exceeds the per-entry budget on a given bar simply can't
    afford even one share that bar (shares floors to 0) and is skipped, same
    as the existing `spend <= 0` skip below.

    cash_yield_percent (annualized, e.g. 4.0 for 4%/year) compounds onto
    whatever `cash` is sitting uninvested between bars -- modeling a real
    brokerage's cash-sweep / money-market yield instead of idle cash
    earning nothing (the previous, and still-default, behavior when this is
    None). Accrues over the ACTUAL elapsed calendar days between
    consecutive bars (not a flat per-bar amount), so it's correct
    regardless of bar resolution and still accrues over weekend/holiday
    gaps between daily bars, same as a real cash sweep would.
    """
    strategy.prepare_universe(universe)
    signals_raw = {sym: strategy.generate_signals(bars) for sym, bars in universe.items()}
    per_symbol = {
        sym: _apply_fill_timing(signals_raw[sym], universe[sym], fill_timing) for sym in universe
    }
    # Precomputed once per symbol, like an indicator -- only trailing stops
    # that resolve from price history (e.g. Chandelier's rolling highest-high
    # minus ATR) return anything here; a peak-since-entry stop has no such
    # precomputable series and is evaluated live against _OpenPosition.best_price
    # instead (see the exits loop below).
    trailing_stop_reference: dict[str, pd.Series | None] = (
        {sym: strategy.trailing_stop.reference_series(universe[sym]) for sym in universe}
        if strategy.trailing_stop is not None
        else {}
    )
    calendar = sorted(set().union(*(bars.df.index for bars in universe.values())))
    if display_start is not None:
        calendar = [t for t in calendar if t >= display_start]
    marks = {sym: bars.closes.reindex(calendar).ffill() for sym, bars in universe.items()}
    n = len(universe)
    strategy_name = type(strategy).__name__
    next_trade_id = count(1)
    # Converted once from the annualized rate to an equivalent daily
    # compounding rate -- applied below scaled by however many ACTUAL
    # calendar days elapsed since the previous bar (see docstring).
    cash_yield_daily_rate = (
        (1 + cash_yield_percent / 100) ** (1 / 365.25) - 1 if cash_yield_percent is not None else None
    )

    cash = initial_capital
    open_positions: dict[str, _OpenPosition] = {}
    last_exit: dict[str, LastExit] = {}
    trades: list[Trade] = []
    equity_values: list[float] = []
    previous_t: pd.Timestamp | None = None

    for t in calendar:
        # Idle-cash yield: accrues from the previous bar up to this one --
        # skipped on the very first bar (nothing has elapsed yet to accrue
        # over) -- before any of this bar's own exits/entries touch `cash`.
        if cash_yield_daily_rate is not None and previous_t is not None:
            elapsed_days = (t - previous_t).total_seconds() / 86400
            cash *= (1 + cash_yield_daily_rate) ** elapsed_days
        previous_t = t

        # 0. Mark-to-market open positions for MFE/MAE tracking, and snapshot
        # equity BEFORE this bar's exits/entries (used to tag equity_at_exit).
        for sym, pos in open_positions.items():
            mark = marks[sym].loc[t]
            pos.best_price = max(pos.best_price, mark)
            pos.worst_price = min(pos.worst_price, mark)
            # Chart annotation only (see Trade.step_events) -- records the
            # bar a stepped trailing stop's milestone count first increased,
            # independent of whether/when the stop itself later fires.
            if strategy.trailing_stop is not None:
                step = strategy.trailing_stop.current_step(
                    t, pos.trade.entry_price, pos.best_price, trailing_stop_reference.get(sym)
                )
                if step is not None and step > pos.steps_seen:
                    pos.steps_seen = step
                    step_stop = strategy.trailing_stop.stop_price(
                        t, pos.trade.entry_price, pos.best_price, trailing_stop_reference.get(sym)
                    )
                    if step_stop is not None:
                        pos.trade.step_events.append((t, step, step_stop))
        equity_before_exits = cash + sum(
            pos.trade.shares * marks[sym].loc[t] for sym, pos in open_positions.items()
        )

        # 1. EXITS first (frees cash for same-bar reuse)
        for sym in list(open_positions):
            buy_trig, sell_trig, _, sell_reason, fill_price = per_symbol[sym]
            bars = universe[sym]
            if t not in bars.df.index:
                continue
            pos = open_positions[sym]
            trade = pos.trade
            price = fill_price.loc[t]
            trailing_stop_price = (
                strategy.trailing_stop.stop_price(t, trade.entry_price, pos.best_price, trailing_stop_reference.get(sym))
                if strategy.trailing_stop is not None
                else None
            )
            reason: str | None = None
            explanation: str | None = None
            stop_level: float | None = None
            # Whichever of the fixed stop-loss / trailing stop is TIGHTER
            # (the higher level, for a long position) governs -- not simply
            # "fixed always wins a same-bar tie" (the previous rule). On a
            # single bar that gaps past both at once (e.g. a circuit-breaker
            # crash day), price falls through the higher level first even
            # within that one bar, so attributing the exit to the lower
            # (looser) one mislabels why the trade actually closed. Both
            # stop levels are checked ahead of the strategy's own sell
            # signal, same priority as before.
            fixed_stop_price = (
                trade.entry_price * (1 - strategy.entry_stop_loss_percent / 100)
                if strategy.entry_stop_loss_percent is not None
                else None
            )
            breached = []
            if fixed_stop_price is not None and price <= fixed_stop_price:
                breached.append(("stop_loss", fixed_stop_price))
            if trailing_stop_price is not None and price <= trailing_stop_price:
                breached.append(("trailing_stop", trailing_stop_price))
            if breached:
                reason, stop_level = max(breached, key=lambda item: item[1])
                if reason == "stop_loss":
                    percent_below = (trade.entry_price - price) / trade.entry_price * 100
                    explanation = (
                        f"Stop-loss: price {price:.2f} is {percent_below:.1f}% below entry "
                        f"{trade.entry_price:.2f} (threshold {strategy.entry_stop_loss_percent:.1f}%)"
                    )
                else:
                    explanation = strategy.trailing_stop.explain(
                        price, trade.entry_price, pos.best_price, trailing_stop_price
                    )
            elif sell_trig.loc[t]:
                reason = "signal"
                explanation = sell_reason.loc[t]
            if reason:
                exit_fee = commission_schedule.commission(trade.shares, price, "sell")
                cash += trade.shares * price - exit_fee
                pnl = (price - trade.entry_price) * trade.shares - trade.entry_commission - exit_fee

                trade.exit_date = t
                trade.exit_price = price
                trade.exit_commission = exit_fee
                trade.exit_reason = reason
                trade.exit_explanation = explanation
                trade.equity_at_exit = equity_before_exits
                trade.pnl = pnl
                trade.return_percent = pnl / (trade.entry_price * trade.shares) * 100
                trade.holding_period_days = (t - trade.entry_date).days
                trade.holding_period_bars = bars.df.index.get_loc(t) - bars.df.index.get_loc(trade.entry_date)
                trade.max_favorable_excursion_percent = (
                    (pos.best_price - trade.entry_price) / trade.entry_price * 100
                )
                trade.max_adverse_excursion_percent = (
                    (pos.worst_price - trade.entry_price) / trade.entry_price * 100
                )
                if strategy.entry_stop_loss_percent:
                    initial_risk_dollars = trade.shares * trade.entry_price * strategy.entry_stop_loss_percent / 100
                    trade.r_multiple = pnl / initial_risk_dollars if initial_risk_dollars else None

                last_exit[sym] = LastExit(
                    date=t, reason=reason, entry_price=trade.entry_price, stop_price=stop_level
                )
                del open_positions[sym]

        # 2. ENTRIES: one equity_now snapshot per bar, shared by same-bar entries
        equity_now = cash + sum(pos.trade.shares * marks[sym].loc[t] for sym, pos in open_positions.items())
        for sym, bars in universe.items():
            if sym in open_positions:
                continue
            buy_trig, _, buy_reason, _, fill_price = per_symbol[sym]
            if t not in bars.df.index or not buy_trig.loc[t]:
                continue
            if strategy.reentry_policy is not None and not strategy.reentry_policy.allow_entry(
                sym, t, last_exit.get(sym), buy_trig, bars
            ):
                continue
            price = fill_price.loc[t]
            budget = min(equity_now * strategy.position_size_fraction(n), cash)
            if budget <= 0 or price <= 0:
                continue
            shares = budget / price
            if not allow_fractional_shares:
                shares = math.floor(shares)
                if shares <= 0:
                    continue
            spend = shares * price
            entry_fee = commission_schedule.commission(shares, price, "buy")
            cash -= spend + entry_fee
            explanation = buy_reason.loc[t]

            trade = Trade(
                trade_id=next(next_trade_id),
                symbol=sym,
                strategy_name=strategy_name,
                direction="long",
                entry_date=t,
                entry_price=price,
                shares=shares,
                entry_commission=entry_fee,
                entry_explanation=explanation,
                equity_at_entry=equity_now,
                position_size_percent=spend / equity_now * 100,
                initial_risk_percent=strategy.entry_stop_loss_percent,
            )
            trades.append(trade)
            open_positions[sym] = _OpenPosition(trade=trade, best_price=price, worst_price=price)

        equity_values.append(
            cash + sum(pos.trade.shares * marks[sym].loc[t] for sym, pos in open_positions.items())
        )

    equity = pd.Series(equity_values, index=pd.DatetimeIndex(calendar))
    return equity, trades
