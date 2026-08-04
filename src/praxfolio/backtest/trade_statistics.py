from __future__ import annotations

from dataclasses import dataclass

from .trade import Trade


@dataclass
class TradeStatistics:
    """Trade-quality summary, distinct from the equity-curve-based Metrics
    (Sharpe/CAGR/drawdown) -- the standard "trade statistics" block of a
    backtest report. All percent/ratio fields are computed over CLOSED
    trades only (still-open trades have no pnl/return yet to count)."""

    num_trades: int  # all Trade records, closed + still open
    num_open_trades: int  # still open (no exit yet) at the end of the backtest window
    num_winning_trades: int  # closed trades with pnl > 0
    num_losing_trades: int  # closed trades with pnl <= 0

    win_rate_percent: float
    # winning trades / all CLOSED trades * 100 -- "of the trades that
    # finished, what percent made money." Says nothing about *how much*
    # was made or lost per trade -- pair with payoff_ratio for that.

    average_win_percent: float  # mean return_percent across winning trades only
    average_loss_percent: float  # mean return_percent across losing trades only (negative)

    payoff_ratio: float
    # average_win_percent / abs(average_loss_percent) -- how much bigger a
    # typical win is than a typical loss. A low win rate can still be a
    # good strategy if payoff_ratio is high enough (win big, lose small).

    gross_profit: float  # sum of pnl across winning trades, in dollars
    gross_loss: float  # sum of |pnl| across losing trades, in dollars
    total_pnl: float  # net pnl across all closed trades, in dollars = gross_profit - gross_loss

    profit_factor: float
    # gross_profit / gross_loss -- dollars of profit earned per dollar of
    # loss taken. >1 means the closed trades were profitable overall, <1
    # means they lost money overall, REGARDLESS of win_rate_percent (a
    # strategy can win 80% of trades and still have profit_factor < 1 if
    # the rare losses are large enough). inf if there were no losing trades.

    average_trade_percent: float
    # mean return_percent across ALL closed trades (wins and losses
    # combined, not two separate averages) -- the "typical" single-trade
    # outcome, positive or negative.

    expectancy_percent: float
    # (win_rate/100 * average_win_percent) + ((1 - win_rate/100) * average_loss_percent)
    # -- the expected return of a trade before you know whether it'll win
    # or lose, combining win_rate_percent and payoff_ratio into one number.
    # Positive expectancy is the baseline requirement for a strategy to be
    # worth trading at all, independent of win rate alone.

    average_holding_period_days: float
    max_consecutive_wins: int
    max_consecutive_losses: int

    average_r_multiple: float
    # mean of Trade.r_multiple across closed trades that had a stop-loss
    # configured (a defined risk unit); NaN if none did. R-multiple
    # measures a trade's P&L relative to what you risked losing, not its
    # raw percent return -- e.g. +2R means the trade made twice what a
    # full stop-out would have cost.

    average_favorable_excursion_percent: float
    # mean of Trade.max_favorable_excursion_percent across closed trades --
    # the typical best unrealized gain reached before exit. Compared
    # against average_trade_percent, a big gap shows how much of the peak
    # move was typically given back before the strategy actually exited.

    average_adverse_excursion_percent: float
    # mean of Trade.max_adverse_excursion_percent across closed trades --
    # the typical worst unrealized loss (drawdown) a trade sat through
    # before working out or being closed.

    average_trade_volatility_percent: float
    # mean of Trade.volatility_percent across closed trades that have one
    # (skips trades too short to define a std -- see that field's own
    # docstring) -- the typical bar-to-bar choppiness of a HELD trade,
    # distinct from average_favorable/adverse_excursion_percent above
    # (those mark single best/worst POINTS, this measures how volatile the
    # whole ride was). NaN if no closed trade had one defined.

    best_trade: Trade | None
    worst_trade: Trade | None


def compute_trade_statistics(trades: list[Trade]) -> TradeStatistics:
    closed = [t for t in trades if not t.is_open]
    wins = [t for t in closed if t.pnl is not None and t.pnl > 0]
    losses = [t for t in closed if t.pnl is not None and t.pnl <= 0]

    win_rate_percent = len(wins) / len(closed) * 100 if closed else float("nan")
    average_win_percent = sum(t.return_percent for t in wins) / len(wins) if wins else float("nan")
    average_loss_percent = sum(t.return_percent for t in losses) / len(losses) if losses else float("nan")
    payoff_ratio = (
        average_win_percent / abs(average_loss_percent)
        if losses and average_loss_percent != 0
        else float("nan")
    )

    gross_profit = sum(t.pnl for t in wins)
    gross_loss = abs(sum(t.pnl for t in losses))
    total_pnl = gross_profit - gross_loss
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = float("inf") if gross_profit > 0 else float("nan")

    average_trade_percent = sum(t.return_percent for t in closed) / len(closed) if closed else float("nan")
    win_rate_fraction = win_rate_percent / 100 if closed else float("nan")
    expectancy_percent = (
        win_rate_fraction * average_win_percent + (1 - win_rate_fraction) * average_loss_percent
        if closed and wins and losses
        else average_trade_percent
    )

    average_holding_period_days = (
        sum(t.holding_period_days for t in closed) / len(closed) if closed else float("nan")
    )

    r_multiples = [t.r_multiple for t in closed if t.r_multiple is not None]
    average_r_multiple = sum(r_multiples) / len(r_multiples) if r_multiples else float("nan")

    average_favorable_excursion_percent = (
        sum(t.max_favorable_excursion_percent for t in closed) / len(closed) if closed else float("nan")
    )
    average_adverse_excursion_percent = (
        sum(t.max_adverse_excursion_percent for t in closed) / len(closed) if closed else float("nan")
    )

    trade_volatilities = [t.volatility_percent for t in closed if t.volatility_percent is not None]
    average_trade_volatility_percent = (
        sum(trade_volatilities) / len(trade_volatilities) if trade_volatilities else float("nan")
    )

    max_consecutive_wins = _longest_streak(closed, winning=True)
    max_consecutive_losses = _longest_streak(closed, winning=False)

    best_trade = max(closed, key=lambda t: t.pnl) if closed else None
    worst_trade = min(closed, key=lambda t: t.pnl) if closed else None

    return TradeStatistics(
        num_trades=len(trades),
        num_open_trades=len(trades) - len(closed),
        num_winning_trades=len(wins),
        num_losing_trades=len(losses),
        win_rate_percent=win_rate_percent,
        average_win_percent=average_win_percent,
        average_loss_percent=average_loss_percent,
        payoff_ratio=payoff_ratio,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        total_pnl=total_pnl,
        profit_factor=profit_factor,
        average_trade_percent=average_trade_percent,
        expectancy_percent=expectancy_percent,
        average_holding_period_days=average_holding_period_days,
        max_consecutive_wins=max_consecutive_wins,
        max_consecutive_losses=max_consecutive_losses,
        average_r_multiple=average_r_multiple,
        average_favorable_excursion_percent=average_favorable_excursion_percent,
        average_adverse_excursion_percent=average_adverse_excursion_percent,
        average_trade_volatility_percent=average_trade_volatility_percent,
        best_trade=best_trade,
        worst_trade=worst_trade,
    )


def _longest_streak(closed_trades: list[Trade], winning: bool) -> int:
    """Longest run of consecutive winning (or losing) trades, in exit order."""
    ordered = sorted(closed_trades, key=lambda t: t.exit_date)
    longest = current = 0
    for t in ordered:
        is_win = t.pnl is not None and t.pnl > 0
        if is_win == winning:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest
