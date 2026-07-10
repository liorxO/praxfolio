from __future__ import annotations

from dataclasses import dataclass
from itertools import count

import pandas as pd

from quantcadence.models import BarSeries
from quantcadence.strategies import Signals, Strategy

from .fees import CommissionSchedule
from .fill_timing import FillTiming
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


def walk(
    strategy: Strategy,
    universe: dict[str, BarSeries],
    commission_schedule: CommissionSchedule,
    initial_capital: float,
    fill_timing: FillTiming,
) -> tuple[pd.Series, list[Trade]]:
    """Sequential bar-by-bar walk: long-only, equal-weight (static N),
    shared cash pool, fee-accurate compounding equity curve.

    Each Trade is created once, at entry, and mutated in place at exit --
    never appended twice for the same round trip, so len(trades) and
    per-trade stats aren't double-counted for closed trades relative to
    still-open ones.
    """
    signals_raw = {sym: strategy.generate_signals(bars) for sym, bars in universe.items()}
    per_symbol = {
        sym: _apply_fill_timing(signals_raw[sym], universe[sym], fill_timing) for sym in universe
    }
    calendar = sorted(set().union(*(bars.df.index for bars in universe.values())))
    marks = {sym: bars.closes.reindex(calendar).ffill() for sym, bars in universe.items()}
    n = len(universe)
    strategy_name = type(strategy).__name__
    next_trade_id = count(1)

    cash = initial_capital
    open_positions: dict[str, _OpenPosition] = {}
    trades: list[Trade] = []
    equity_values: list[float] = []

    for t in calendar:
        # 0. Mark-to-market open positions for MFE/MAE tracking, and snapshot
        # equity BEFORE this bar's exits/entries (used to tag equity_at_exit).
        for sym, pos in open_positions.items():
            mark = marks[sym].loc[t]
            pos.best_price = max(pos.best_price, mark)
            pos.worst_price = min(pos.worst_price, mark)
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
            reason: str | None = None
            explanation: str | None = None
            if strategy.stop_loss_percent is not None and price <= trade.entry_price * (
                1 - strategy.stop_loss_percent / 100
            ):
                reason = "stop_loss"
                percent_below = (trade.entry_price - price) / trade.entry_price * 100
                explanation = (
                    f"Stop-loss: price {price:.2f} is {percent_below:.1f}% below entry "
                    f"{trade.entry_price:.2f} (threshold {strategy.stop_loss_percent:.1f}%)"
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
                if strategy.stop_loss_percent:
                    initial_risk_dollars = trade.shares * trade.entry_price * strategy.stop_loss_percent / 100
                    trade.r_multiple = pnl / initial_risk_dollars if initial_risk_dollars else None

                del open_positions[sym]

        # 2. ENTRIES: one equity_now snapshot per bar, shared by same-bar entries
        equity_now = cash + sum(pos.trade.shares * marks[sym].loc[t] for sym, pos in open_positions.items())
        for sym, bars in universe.items():
            if sym in open_positions:
                continue
            buy_trig, _, buy_reason, _, fill_price = per_symbol[sym]
            if t not in bars.df.index or not buy_trig.loc[t]:
                continue
            price = fill_price.loc[t]
            spend = min(equity_now / n, cash)
            if spend <= 0 or price <= 0:
                continue
            shares = spend / price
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
                initial_risk_percent=strategy.stop_loss_percent,
            )
            trades.append(trade)
            open_positions[sym] = _OpenPosition(trade=trade, best_price=price, worst_price=price)

        equity_values.append(
            cash + sum(pos.trade.shares * marks[sym].loc[t] for sym, pos in open_positions.items())
        )

    equity = pd.Series(equity_values, index=pd.DatetimeIndex(calendar))
    return equity, trades
