from __future__ import annotations

import pandas as pd

# Same D/W/M/Y vocabulary as the Equity chart's own candle period selector
# (see _EQUITY_CANDLE_PERIODS in charts/equity.py) -- "every month" always
# means "the first trading day of each calendar month," so a contribution
# schedule reads exactly like the period boundaries a reader already sees
# on the chart.
_PANDAS_FREQ = {"daily": "D", "weekly": "W", "monthly": "M", "yearly": "Y"}


def contribution_dates(index: pd.DatetimeIndex, frequency: str) -> pd.DatetimeIndex:
    """The first trading bar of every period AFTER the very first one in
    `index` -- excludes index[0] itself, since that bar already carries
    initial_capital, not a contribution (see walk()'s own docstring).
    Rolls forward over weekends/holidays automatically, same as any
    period-boundary bucketing: a bar landing mid-period never triggers a
    contribution, only the first bar of a NEW period does.

    Shared by walk() (to actually inject the cash) and BuyAndHoldStrategy
    (to re-fire its own buy trigger on the same dates, so a DCA benchmark
    keeps buying more shares instead of leaving contributed cash idle) --
    one definition of "every month" for both, so the strategy's own
    contribution schedule and its buy-and-hold benchmark's schedule can
    never drift apart.
    """
    if len(index) < 2:
        return pd.DatetimeIndex([])
    freq = _PANDAS_FREQ[frequency]
    # tz_localize(None) only to silence to_period()'s tz-drop UserWarning --
    # doesn't change which calendar bucket any bar lands in (same fix as
    # _equity_period_candles in charts/equity.py).
    naive = index.tz_localize(None) if index.tz is not None else index
    periods = naive.to_period(freq)
    is_period_start = periods[1:] != periods[:-1]
    return index[1:][is_period_start]
