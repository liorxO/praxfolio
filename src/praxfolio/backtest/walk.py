from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import count

import pandas as pd

from praxfolio.models import BarSeries
from praxfolio.strategies import Signals, Strategy

from .contribution import contribution_dates
from .fees import CommissionSchedule
from .fill_timing import FillTiming
from .reentry_policy import LastExit
from .trade import Trade


def _apply_fill_timing(signals: Signals, bars: BarSeries, timing: FillTiming):
    """Returns (buy_trigger, sell_trigger, buy_reason, sell_reason, fill_price,
    raw_fill_price). raw_fill_price mirrors fill_price exactly (same CLOSE-vs-
    NEXT_OPEN bar, no extra shift of its own -- the shift already happened to
    the TRIGGER series above, not to whichever price column is read once a
    bar is actually being filled) but drawn from BarSeries.raw_closes/
    raw_opens instead -- see that property's own docstring for why walk.py's
    entries loop needs the as-traded price, not the split-adjusted one, for
    its affordability check."""
    if timing is FillTiming.CLOSE:
        return (
            signals.buy_trigger, signals.sell_trigger, signals.buy_reason, signals.sell_reason,
            bars.closes, bars.raw_closes,
        )
    # NEXT_OPEN: shift triggers (and their reason strings, same index alignment)
    # forward one bar, fill at that bar's open. A trigger on the LAST bar has
    # nowhere to shift into and is dropped -- correctly modeling "no execution
    # possible within this window."
    buy = signals.buy_trigger.shift(1, fill_value=False)
    sell = signals.sell_trigger.shift(1, fill_value=False)
    buy_reason = signals.buy_reason.shift(1)
    sell_reason = signals.sell_reason.shift(1)
    return buy, sell, buy_reason, sell_reason, bars.df["open"], bars.raw_opens


@dataclass
class _OpenPosition:
    """Internal bookkeeping for a still-open Trade: a reference to the same
    Trade object recorded in the walk's `trades` list (mutated in place at
    exit, never duplicated) plus the running best/worst mark price needed
    for MFE/MAE."""

    trade: Trade
    best_price: float
    worst_price: float
    milestones_seen: int = 0  # highest TrailingStop.current_milestone() logged so far (see trade.milestone_events)


def walk(
    strategy: Strategy,
    universe: dict[str, BarSeries],
    commission_schedule: CommissionSchedule,
    initial_capital: float,
    fill_timing: FillTiming,
    display_start: pd.Timestamp | None = None,
    allow_fractional_shares: bool = False,
    cash_yield_percent: float | None = None,
    contribution_amount: float | None = None,
    contribution_frequency: str | None = None,
) -> tuple[pd.Series, list[Trade], pd.Series]:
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

    contribution_amount/contribution_frequency (both None by default, the
    previous/still-default behavior of a single lump-sum initial_capital
    and nothing more): with both set, `contribution_amount` dollars are
    added to `cash` on the first trading bar of every subsequent
    daily/weekly/monthly/yearly period (see contribution_dates) -- modeling
    a real investor's periodic DCA deposit. The new cash is simply
    available for that same bar's entries, sized exactly like any other
    cash the strategy happens to be holding (see the entries loop's
    `equity_now`/`budget` -- a strategy that's currently flat picks it up
    on its own next signal; one that's already fully invested in every
    symbol it wants just leaves it in `cash` until its next signal, same as
    idle cash from a big win would sit today). Returns a third `pd.Series`
    (aligned 1:1 with the returned `equity`) giving each bar's contributed
    amount (0.0 on every non-contribution bar) -- needed downstream by
    compute_metrics for a money-weighted return, since a naive
    equity[-1]/equity[0] silently overstates performance once external
    cash has been added mid-run.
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
    # Per-bar adjusted->raw conversion factor (see BarSeries.
    # split_adjustment_ratio), reindexed/ffilled exactly like `marks` above
    # so it's always defined wherever a mark is -- used below to give a
    # milestone's stop level a real-dollar equivalent for chart display,
    # without disturbing the adjusted-scale value ReentryPolicy actually
    # computes reentry decisions from.
    raw_ratios = {
        sym: bars.split_adjustment_ratio.reindex(calendar).ffill() for sym, bars in universe.items()
    }
    n = len(universe)
    strategy_name = type(strategy).__name__
    next_trade_id = count(1)
    # Converted once from the annualized rate to an equivalent daily
    # compounding rate -- applied below scaled by however many ACTUAL
    # calendar days elapsed since the previous bar (see docstring).
    cash_yield_daily_rate = (
        (1 + cash_yield_percent / 100) ** (1 / 365.25) - 1 if cash_yield_percent is not None else None
    )
    contribution_schedule = (
        set(contribution_dates(pd.DatetimeIndex(calendar), contribution_frequency))
        if contribution_amount and contribution_frequency
        else set()
    )

    cash = initial_capital
    open_positions: dict[str, _OpenPosition] = {}
    last_exit: dict[str, LastExit] = {}
    trades: list[Trade] = []
    equity_values: list[float] = []
    contribution_values: list[float] = []
    previous_t: pd.Timestamp | None = None

    for t in calendar:
        # Idle-cash yield: accrues from the previous bar up to this one --
        # skipped on the very first bar (nothing has elapsed yet to accrue
        # over) -- before any of this bar's own exits/entries touch `cash`.
        if cash_yield_daily_rate is not None and previous_t is not None:
            elapsed_days = (t - previous_t).total_seconds() / 86400
            cash *= (1 + cash_yield_daily_rate) ** elapsed_days
        previous_t = t

        # Periodic contribution: same "mutate cash once per bar based on
        # calendar time, before this bar's own exits/entries" precedent as
        # the cash-yield step just above -- the new cash is then available
        # for this same bar's entries below.
        contributed_this_bar = contribution_amount if t in contribution_schedule else 0.0
        if contributed_this_bar:
            cash += contributed_this_bar
        contribution_values.append(contributed_this_bar)

        # 0. Mark-to-market open positions for MFE/MAE tracking, and snapshot
        # equity BEFORE this bar's exits/entries (used to tag equity_at_exit).
        for sym, pos in open_positions.items():
            mark = marks[sym].loc[t]
            pos.best_price = max(pos.best_price, mark)
            pos.worst_price = min(pos.worst_price, mark)
            # Chart annotation only (see Trade.milestone_events) -- records
            # the bar a milestone-based trailing stop's milestone count first
            # increased, independent of whether/when the stop itself later
            # fires.
            if strategy.trailing_stop is not None:
                milestone = strategy.trailing_stop.current_milestone(
                    t, pos.trade.entry_price, pos.best_price, trailing_stop_reference.get(sym)
                )
                if milestone is not None and milestone > pos.milestones_seen:
                    pos.milestones_seen = milestone
                    milestone_stop = strategy.trailing_stop.stop_price(
                        t, pos.trade.entry_price, pos.best_price, trailing_stop_reference.get(sym)
                    )
                    if milestone_stop is not None:
                        milestone_stop_raw = milestone_stop * raw_ratios[sym].loc[t]
                        pos.trade.milestone_events.append((t, milestone, milestone_stop, milestone_stop_raw))
        equity_before_exits = cash + sum(
            pos.trade.shares * marks[sym].loc[t] for sym, pos in open_positions.items()
        )

        # 1. EXITS first (frees cash for same-bar reuse)
        for sym in list(open_positions):
            buy_trig, sell_trig, _, sell_reason, fill_price, raw_fill_price = per_symbol[sym]
            bars = universe[sym]
            if t not in bars.df.index:
                continue
            pos = open_positions[sym]
            trade = pos.trade
            price = fill_price.loc[t]
            raw_price = raw_fill_price.loc[t]
            trailing_stop_price = (
                strategy.trailing_stop.stop_price(t, trade.entry_price, pos.best_price, trailing_stop_reference.get(sym))
                if strategy.trailing_stop is not None
                else None
            )
            reason: str | None = None
            explanation: str | None = None
            stop_level: float | None = None
            # Whichever of the fixed stop / trailing stop is TIGHTER
            # (the higher level, for a long position) governs -- not simply
            # "fixed always wins a same-bar tie" (the previous rule). On a
            # single bar that gaps past both at once (e.g. a circuit-breaker
            # crash day), price falls through the higher level first even
            # within that one bar, so attributing the exit to the lower
            # (looser) one mislabels why the trade actually closed. Both
            # stop levels are checked ahead of the strategy's own sell
            # signal, same priority as before.
            fixed_stop_price = (
                strategy.entry_stop.stop_price(trade.entry_price, pos.best_price)
                if strategy.entry_stop is not None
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
                    guard = strategy.entry_stop.early_profit_guard
                    # A raised (above-entry) stop means EarlyProfitGuard
                    # activated on this trade -- the exit locks in a gain,
                    # not a loss, despite the "stop_loss" reason tag (see
                    # EntryStop's own docstring on why it doesn't say "loss").
                    if guard is not None and fixed_stop_price > trade.entry_price:
                        percent_above = (price - trade.entry_price) / trade.entry_price * 100
                        explanation = (
                            f"Stop (early profit guard): price {price:.2f} is {percent_above:+.1f}% vs entry "
                            f"{trade.entry_price:.2f} -- guard raised the stop to "
                            f"{guard.stop_above_entry_percent:.1f}% above entry after peak gain reached "
                            f"{guard.min_gain_percent:.1f}%"
                        )
                    else:
                        percent_below = (trade.entry_price - price) / trade.entry_price * 100
                        explanation = (
                            f"Stop-loss: price {price:.2f} is {percent_below:.1f}% below entry "
                            f"{trade.entry_price:.2f} (threshold {strategy.entry_stop.percent:.1f}%)"
                        )
                else:
                    explanation = strategy.trailing_stop.explain(
                        price, trade.entry_price, pos.best_price, trailing_stop_price
                    )
            elif sell_trig.loc[t]:
                reason = "signal"
                explanation = sell_reason.loc[t]
            if reason:
                # NOTE: uses trade.shares (adjusted-scale) as-is, same as
                # before raw-price fills existed. A per-share-rate schedule
                # (PerShareCommission, RegulatorySellFees' FINRA TAF) will
                # slightly undercharge for a symbol with real split history
                # held across an entry -- CommissionSchedule.commission()'s
                # own (shares, price) signature computes a NOTIONAL-based
                # term (shares * price) and a PURE-per-share term from the
                # very same `shares` argument, so passing the real (as-
                # traded) share count here to fix the per-share term would
                # simultaneously corrupt the notional term (real_shares
                # isn't scale-matched with this adjusted `price` -- their
                # product is meaningless). Fixing that properly needs
                # CommissionSchedule's own interface to take both shares
                # AND real_shares separately; left as a known, narrow gap
                # rather than risking that broader change here.
                exit_fee = commission_schedule.commission(trade.shares, price, "sell")
                cash += trade.shares * price - exit_fee
                pnl = (price - trade.entry_price) * trade.shares - trade.entry_commission - exit_fee

                trade.exit_date = t
                trade.exit_price = price
                trade.raw_exit_price = raw_price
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
                # Same `marks` series MFE/MAE are tracked from above, sliced
                # to exactly the bars this trade was open -- std() of its
                # own bar-over-bar % returns needs >= 2 return observations
                # (>= 3 marked bars) to be defined; pandas' std() already
                # returns NaN below that, this just maps NaN to None to
                # match every other optional Trade field's own convention.
                held_returns = marks[sym].loc[trade.entry_date:t].pct_change().dropna()
                held_volatility = held_returns.std()
                trade.volatility_percent = float(held_volatility * 100) if pd.notna(held_volatility) else None
                if strategy.entry_stop is not None:
                    initial_risk_dollars = trade.shares * trade.entry_price * abs(strategy.entry_stop.percent) / 100
                    trade.r_multiple = pnl / initial_risk_dollars if initial_risk_dollars else None

                last_exit[sym] = LastExit(
                    date=t,
                    reason=reason,
                    entry_price=trade.entry_price,
                    stop_price=stop_level,
                    milestone_events=tuple(trade.milestone_events),
                )
                del open_positions[sym]

        # 2. ENTRIES: one equity_now snapshot per bar, shared by same-bar entries
        cash_before_entries = cash
        equity_now = cash + sum(pos.trade.shares * marks[sym].loc[t] for sym, pos in open_positions.items())
        for sym, bars in universe.items():
            # allow_position_topup (BuyAndHoldStrategy with a contribution
            # schedule -- see its own docstring) is the one case a symbol
            # already held can still fire a fresh entry: instead of opening
            # a second, independent lot, this tops up the EXISTING Trade
            # (weighted-average cost basis) below, so a DCA benchmark keeps
            # buying more shares with each contribution rather than leaving
            # them idle. Every other strategy keeps today's behavior
            # exactly: already holding `sym` skips it outright.
            topping_up = sym in open_positions and strategy.allow_position_topup
            if sym in open_positions and not topping_up:
                continue
            buy_trig, _, buy_reason, _, fill_price, raw_fill_price = per_symbol[sym]
            if t not in bars.df.index or not buy_trig.loc[t]:
                continue
            # A top-up isn't a re-entry after a real exit (the position
            # never closed), so reentry_policy -- which only ever gates
            # entries following an actual exit -- doesn't apply here.
            if not topping_up and strategy.reentry_policy is not None and not strategy.reentry_policy.allow_entry(
                sym, t, last_exit.get(sym), buy_trig, bars
            ):
                continue
            price = fill_price.loc[t]
            raw_price = raw_fill_price.loc[t]
            # Topping up spends this symbol's fraction of whatever cash was
            # available at the START of this bar (i.e. mainly just the new
            # contribution, since a fully-invested buy-and-hold otherwise
            # sits near zero cash) -- NOT equity_now's fraction, which would
            # target this symbol's share of the WHOLE portfolio and let
            # whichever symbol is iterated first claim the entire
            # contribution before a later symbol ever saw any of it.
            budget = (
                min(cash_before_entries * strategy.position_size_fraction(n), cash)
                if topping_up
                else min(equity_now * strategy.position_size_fraction(n), cash)
            )
            if budget <= 0 or price <= 0:
                continue
            if allow_fractional_shares:
                shares = budget / price
            else:
                # Floor to a whole REAL (as-traded) share count, not a
                # whole adjusted-scale one -- see BarSeries.raw_closes'
                # own docstring. A heavily reverse-split symbol's adjusted
                # price can be inflated to a wildly unaffordable-looking
                # figure purely from splits that hadn't happened yet as of
                # this date; the affordability check belongs against the
                # REAL historical price. Converted back to `price`-scale
                # units afterward (same dollar spend, expressed the exact
                # same way every other trade's shares already are) so
                # nothing downstream -- equity, P&L, exits, MFE/MAE --
                # needs to know or care that this conversion happened.
                if raw_price <= 0:
                    continue
                real_shares = math.floor(budget / raw_price)
                if real_shares <= 0:
                    continue
                shares = real_shares * raw_price / price
            spend = shares * price
            # NOTE: uses `shares` (adjusted-scale) as-is -- see the exits
            # loop's identical note on why passing the real share count
            # here isn't safe without changing CommissionSchedule's own
            # interface (it would corrupt a notional-based fee term
            # computed from the very same argument).
            entry_fee = commission_schedule.commission(shares, price, "buy")
            cash -= spend + entry_fee

            if topping_up:
                trade = open_positions[sym].trade
                total_shares = trade.shares + shares
                # raw_entry_price weighted the same way as entry_price just
                # below (by dollar spend, i.e. shares*price/real_shares*
                # raw_price -- see the non-fractional branch above for why
                # those are the same real dollar amount) -- NOT a true
                # combined real-share-count average, which isn't well
                # defined across lots bought on different dates if a split
                # fell between them (each lot's `shares` is scaled by ITS
                # OWN entry date's split ratio -- see BarSeries.raw_closes).
                # Close enough for a display-only "average cost" figure on
                # what's already a narrow case (a DCA benchmark topping up a
                # symbol that ALSO happens to have split mid-schedule).
                spend_old = trade.shares * trade.entry_price
                spend_new = shares * price
                trade.raw_entry_price = (
                    (trade.raw_entry_price * spend_old + raw_price * spend_new) / (spend_old + spend_new)
                )
                trade.entry_price = (trade.entry_price * trade.shares + price * shares) / total_shares
                trade.shares = total_shares
                trade.entry_commission += entry_fee
                continue

            explanation = buy_reason.loc[t]
            trade = Trade(
                trade_id=next(next_trade_id),
                symbol=sym,
                strategy_name=strategy_name,
                direction="long",
                entry_date=t,
                entry_price=price,
                raw_entry_price=raw_price,
                shares=shares,
                entry_commission=entry_fee,
                entry_explanation=explanation,
                equity_at_entry=equity_now,
                position_size_percent=spend / equity_now * 100,
                initial_risk_percent=abs(strategy.entry_stop.percent) if strategy.entry_stop is not None else None,
            )
            trades.append(trade)
            open_positions[sym] = _OpenPosition(trade=trade, best_price=price, worst_price=price)

        equity_values.append(
            cash + sum(pos.trade.shares * marks[sym].loc[t] for sym, pos in open_positions.items())
        )

    equity = pd.Series(equity_values, index=pd.DatetimeIndex(calendar))
    contributions = pd.Series(contribution_values, index=pd.DatetimeIndex(calendar))
    return equity, trades, contributions
