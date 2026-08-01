from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


def parse_sweep_float(s: str) -> list[float]:
    """'8.0' -> [8.0] (fixed); 'start:stop:step' -> evenly spaced values,
    inclusive of stop (an epsilon guards against float accumulation
    excluding the exact stop, e.g. 1.0:2.0:0.2 landing on 1.9999999999999998
    instead of 2.0)."""
    if ":" not in s:
        return [float(s)]
    parts = s.split(":")
    if len(parts) != 3:
        raise ValueError(f"Range must be start:stop:step, got '{s}'")
    start, stop, step = (float(p) for p in parts)
    if step <= 0:
        raise ValueError(f"Range step must be > 0, got '{s}'")
    values = []
    v = start
    while v <= stop + step * 1e-9:
        values.append(round(v, 10))
        v += step
    return values


def parse_sweep_int(s: str) -> list[int]:
    """Same as parse_sweep_float but for integer-valued flags (e.g. an ATR
    period in bars) -- kept separate so swept ints stay real ints (a period
    of 22.0 bars would otherwise leak into filenames/labels as '22.0')."""
    if ":" not in s:
        return [int(s)]
    parts = s.split(":")
    if len(parts) != 3:
        raise ValueError(f"Range must be start:stop:step, got '{s}'")
    start, stop, step = (int(p) for p in parts)
    if step <= 0:
        raise ValueError(f"Range step must be > 0, got '{s}'")
    return list(range(start, stop + 1, step))


def calmar_ratio(cagr: float, max_drawdown: float) -> float:
    """CAGR / |Max Drawdown| -- reward relative to the worst peak-to-trough
    pain endured, a natural fit for stop-loss tuning specifically since the
    whole point of a stop is limiting drawdown. max_drawdown is always <= 0
    (see Metrics.max_drawdown); 0 itself (never actually drew down) is
    treated as "no drawdown to divide by" rather than a division error."""
    if max_drawdown == 0:
        return float("inf") if cagr > 0 else 0.0
    return cagr / abs(max_drawdown)


# Every one of these already reads "higher raw value = better" -- including
# max_drawdown, since Metrics.max_drawdown is a signed non-positive fraction
# (-0.05 for a shallow 5% dip vs -0.40 for a deep 40% one), so -0.05 > -0.40
# already puts the shallower, better drawdown first under a plain descending
# sort with no separate magnitude/direction handling needed.
OBJECTIVES = ("sharpe", "total_return", "cagr", "calmar", "max_drawdown")


@dataclass
class SweepResult:
    """One grid cell: the swept parameter values that produced it, plus the
    same headline metrics `pf backtest` already prints to the console."""

    params: dict[str, Any]
    sharpe: float
    total_return: float
    cagr: float
    max_drawdown: float
    calmar: float
    num_trades: int
    win_rate_percent: float


def sort_key(objective: str) -> Callable[[SweepResult], float]:
    def key(row: SweepResult) -> float:
        value = getattr(row, objective)
        # NaN (e.g. Sharpe/CAGR undefined for a <1-day window) sorts last,
        # rather than corrupting the whole order (NaN compares false to
        # everything, including itself, so it needs an explicit check).
        if value != value:
            return float("inf")
        return -value

    return key


def write_csv(rows: list[SweepResult], swept_params: list[str], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            *swept_params, "sharpe", "total_return", "cagr", "max_drawdown", "calmar",
            "num_trades", "win_rate_percent",
        ])
        for row in rows:
            writer.writerow([
                *(row.params[p] for p in swept_params),
                f"{row.sharpe:.4f}", f"{row.total_return:.6f}", f"{row.cagr:.6f}",
                f"{row.max_drawdown:.6f}", f"{row.calmar:.4f}",
                row.num_trades, f"{row.win_rate_percent:.2f}",
            ])
