"""SPY/Treasury momentum pilot, separate from the Praxfolio execution engine.

Run from the repository with .venv/bin/python research/monthly_spy_treasury.py.
Use --prices and --yields to replay cached Yahoo adjusted closes and the FRED CSV.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from praxfolio.data import YahooDataSource
from praxfolio.models import DataRequest, Resolution

START = pd.Timestamp("1996-11-20")
END = pd.Timestamp("2026-11-20")
WARMUP = pd.Timestamp("1995-09-01")
FRED_URL = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO&cosd=1995-08-25&coed={END.date()}"
ASSETS = ["SPY", "VFITX", "Bills"]
ORDER_COST = 0.0005
INITIAL_CAPITAL = 10_000.0


def load_prices(cache: Path | None) -> pd.DataFrame:
    if cache:
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        source = YahooDataSource()
        prices = pd.DataFrame({
            symbol: source.get_bars(DataRequest(
                symbol=symbol,
                start=WARMUP.to_pydatetime(),
                end=END.to_pydatetime() + timedelta(days=1),
                resolution=Resolution.D1,
            )).closes
            for symbol in ASSETS[:2]
        })
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    prices = prices[ASSETS[:2]].loc[WARMUP:END]
    if (
        prices.isna().any().any() or (prices <= 0).any().any()
        or not prices.index.is_monotonic_increasing or not prices.index.is_unique
        or prices.index[0] != WARMUP or prices.index[-1] != END or START not in prices.index
    ):
        raise ValueError("Expected complete, aligned SPY and VFITX history on the study dates")
    return prices


def bill_index(index: pd.DatetimeIndex, yield_data: Path | str) -> pd.Series:
    frame = pd.read_csv(yield_data, index_col=0, parse_dates=True, na_values=".")
    yields = frame["DGS3MO"].dropna().astype(float) / 100
    # Wait two business days after the observation before using the quote.
    # Then accrue using the rate known at the start of each daily interval.
    yields.index += pd.offsets.BusinessDay(2)
    available = yields.reindex(index, method="ffill")
    elapsed_days = index.to_series().diff().dt.days.fillna(0)
    accrual = available.shift(1).fillna(available.iloc[0])
    if accrual.isna().any():
        raise ValueError("Bill series needs an available quote before the price history starts")
    return (1 + accrual * elapsed_days / 365).cumprod()


def monthly_targets(levels: pd.DataFrame, lookback_months: int = 12) -> dict[str, pd.DataFrame]:
    month = levels.index.to_period("M")
    month_ends = levels.loc[np.r_[month[:-1] != month[1:], False]]
    momentum = month_ends.pct_change(lookback_months)
    sma = month_ends["SPY"].rolling(10).mean()
    valid = momentum.notna().all(axis=1)
    momentum = momentum.loc[valid]
    spy_risk_on = momentum["SPY"] > momentum["Bills"]
    treasury_risk_on = momentum["VFITX"] > momentum["Bills"]

    stock_or_bills = pd.DataFrame({
        "SPY": spy_risk_on, "VFITX": False, "Bills": ~spy_risk_on,
    }).astype(float)
    treasury_rotation = pd.DataFrame({
        "SPY": spy_risk_on,
        "VFITX": ~spy_risk_on & treasury_risk_on,
        "Bills": ~spy_risk_on & ~treasury_risk_on,
    }).astype(float)
    core = treasury_rotation.mul(0.5)
    core["SPY"] += 0.5
    trend = month_ends.loc[valid, "SPY"] > sma.loc[valid]
    return {
        "SPY buy and hold": pd.DataFrame([[1, 0, 0]], index=[START], columns=ASSETS),
        "Static 50/50 SPY/Treasury": pd.DataFrame([[0.5, 0.5, 0]] * len(momentum), index=momentum.index, columns=ASSETS),
        "Monthly 10-month SMA": pd.DataFrame({"SPY": trend, "VFITX": False, "Bills": ~trend}).astype(float),
        "Monthly SPY or bills": stock_or_bills,
        "Monthly Treasury rotation": treasury_rotation,
        "50% SPY core + rotation": core,
    }


def simulate(
    levels: pd.DataFrame, targets: pd.DataFrame, cost: float = ORDER_COST, *,
    start: pd.Timestamp = START, end: pd.Timestamp = END,
) -> tuple[pd.Series, int]:
    targets = targets.loc[:, levels.columns]
    if not np.allclose(targets.sum(axis=1), 1) or (targets < 0).any().any():
        raise ValueError("Target weights must be long-only and sum to one")
    trading_levels = levels.loc[start:end]
    earlier = targets.loc[:start]
    if earlier.empty:
        raise ValueError("Missing target weights at start")
    orders = {trading_levels.index[0]: earlier.iloc[-1].to_numpy()}
    # Compute on a completed month-end close; fill at the next common close.
    for as_of, weights in targets.loc[targets.index > start].iterrows():
        next_index = trading_levels.index.searchsorted(as_of, side="right")
        if next_index < len(trading_levels):
            orders[trading_levels.index[next_index]] = weights.to_numpy()

    gross = trading_levels.div(trading_levels.shift(1)).fillna(1)
    holdings = np.zeros(len(trading_levels.columns))
    chargeable = trading_levels.columns != "Bills"
    nav = []
    trades = 0
    for date, relatives in zip(gross.index, gross.to_numpy()):
        holdings *= relatives
        if date in orders:
            before = INITIAL_CAPITAL if not nav else holdings.sum()
            weights = orders[date]
            changes = weights * before - holdings
            # Pay 5 bp on each purchase and sale of a fund. Transfers to/from
            # the synthetic bills account do not incur an additional fee.
            trades += int(np.count_nonzero(np.abs(changes[chargeable]) > 0.005))
            fee = cost * np.abs(changes[chargeable]).sum()
            holdings = (before - fee) * weights
        nav.append(holdings.sum())
    return pd.Series(nav, index=trading_levels.index), trades


def drawdown(nav: pd.Series, initial: float | None = None) -> pd.Series:
    peak = nav.cummax()
    return nav / (peak if initial is None else peak.clip(lower=initial)) - 1


def summary(nav: pd.Series, initial: float, start: pd.Timestamp) -> tuple[float, float]:
    years = (nav.index[-1] - start).days / 365.2425
    return (nav.iloc[-1] / initial) ** (1 / years) - 1, drawdown(nav, initial).min()


def write_report(
    path: Path, curves: dict[str, pd.Series], results: pd.DataFrame, *,
    title: str = "Monthly SPY and Treasury momentum research · 1996–2026",
    methods: str = ("Month-end signals, next common close, 5 bp per fund order, before taxes. "
                    "Cash uses a lagged 3-month Treasury yield proxy."),
) -> None:
    figure = make_subplots(rows=3, cols=1, row_heights=[0.20, 0.46, 0.34],
                           subplot_titles=("Backtest results", "Growth of $10,000 (log scale)", "Drawdown from peak"),
                           specs=[[{"type": "table"}], [{"type": "xy"}], [{"type": "xy"}]])
    figure.add_trace(go.Table(
        header={"values": ["Strategy", *results.columns]},
        cells={"values": [results.index, *[results[column] for column in results]]},
    ), row=1, col=1)
    for name, nav in curves.items():
        figure.add_trace(go.Scatter(x=nav.index, y=nav, name=name, legendgroup=name), row=2, col=1)
        figure.add_trace(go.Scatter(x=nav.index, y=drawdown(nav, INITIAL_CAPITAL), name=name,
                                    legendgroup=name, showlegend=False), row=3, col=1)
    figure.update_yaxes(type="log", tickprefix="$", row=2, col=1)
    figure.update_yaxes(tickformat=".0%", row=3, col=1)
    figure.update_layout(
        title=f"{title}<br><sup>{methods}</sup>",
        height=980, template="plotly_white", legend={"orientation": "h", "y": -0.12},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(path, include_plotlyjs=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path)
    parser.add_argument("--yields", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/monthly-spy-treasury-research.html"))
    args = parser.parse_args()
    levels = load_prices(args.prices)
    levels["Bills"] = bill_index(levels.index, args.yields or FRED_URL)
    curves = {}
    rows = {}
    for name, targets in monthly_targets(levels).items():
        nav, trades = simulate(levels, targets)
        curves[name] = nav
        cagr, dd = summary(nav, INITIAL_CAPITAL, START)
        last_decade = nav.loc["2016-11-20":]
        recent_cagr, recent_dd = summary(last_decade, last_decade.iloc[0], last_decade.index[0])
        return_2022 = nav.loc[:"2022-12-31"].iloc[-1] / nav.loc[:"2021-12-31"].iloc[-1] - 1
        rows[name] = [f"{cagr:.2%}", f"{dd:.2%}", f"{recent_cagr:.2%}", f"{recent_dd:.2%}",
                      f"{return_2022:.2%}", f"${nav.iloc[-1]:,.0f}", str(trades)]
    results = pd.DataFrame.from_dict(rows, orient="index",
                                    columns=["CAGR", "Max DD", "Last 10Y CAGR", "Last 10Y DD", "2022", "Ending value", "Orders"])
    print(results.to_string())
    print("\nTreasury rotation sensitivity (12 months remains the research rule)")
    for months in (6, 9, 12):
        targets = monthly_targets(levels, lookback_months=months)["Monthly Treasury rotation"]
        nav, orders = simulate(levels, targets)
        cagr, max_dd = summary(nav, INITIAL_CAPITAL, START)
        trough = drawdown(nav, INITIAL_CAPITAL).idxmin().date()
        print(f"{months:2} months: CAGR {cagr:.2%}, max drawdown {max_dd:.2%} ({trough}), {orders} orders")
    write_report(args.out, curves, results)
    print(f"Chart written to {args.out}")


if __name__ == "__main__":
    main()
