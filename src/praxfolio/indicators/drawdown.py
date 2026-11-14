from __future__ import annotations

import pandas as pd


def drawdown_from_peak(prices: pd.Series) -> pd.Series:
    """Percent distance below the running all-time-high-to-date of `prices`
    -- 0 at a new high, -40 means currently 40% below the highest close seen
    so far. `prices.cummax()` (not a rolling/windowed max) on purpose: this
    is "how deep into the hole are we right now since the last full
    recovery," not a fixed-lookback indicator -- a crash that takes years to
    recover from should stay "underwater" the whole time, not roll off after
    some fixed window."""
    peak = prices.cummax()
    return (prices - peak) / peak * 100
