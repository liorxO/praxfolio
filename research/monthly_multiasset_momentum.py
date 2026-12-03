"""Ten-year comparison of ETF rotation and matched passive benchmarks.

Run from the repo with .venv/bin/python research/monthly_multiasset_momentum.py.
Pass --prices to replay a CSV of aligned Yahoo adjusted closes.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from monthly_spy_treasury import INITIAL_CAPITAL, simulate, summary, write_report
from praxfolio.data import YahooDataSource
from praxfolio.models import DataRequest, Resolution

START = pd.Timestamp("2016-11-21")
END = pd.Timestamp("2026-11-20")
WARMUP = pd.Timestamp("2015-09-01")
MIDPOINT = pd.Timestamp("2021-11-22")
RISK = ["SPY", "QQQ", "IWM", "VEA", "VWO", "VNQ", "DBC"]
DEFENSE = ["IEF", "GLD", "BIL"]
UNIVERSE = RISK + DEFENSE


def load_prices(cache: Path | None) -> pd.DataFrame:
    if cache:
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        source = YahooDataSource()
        prices = pd.concat([
            source.get_bars(DataRequest(
                symbol=ticker, start=WARMUP.to_pydatetime(),
                end=(END + timedelta(days=1)).to_pydatetime(), resolution=Resolution.D1,
            )).closes.rename(ticker)
            for ticker in UNIVERSE
        ], axis=1)
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    prices = prices.loc[WARMUP:END, UNIVERSE]
    if (
        prices.empty or prices.isna().any().any() or (prices <= 0).any().any()
        or not prices.index.is_monotonic_increasing or not prices.index.is_unique
        or prices.index[0] != WARMUP or prices.index[-1] != END
        or START not in prices.index or MIDPOINT not in prices.index
    ):
        raise ValueError("Expected aligned daily adjusted prices for all ten ETFs over the study window")
    return prices


def month_end_returns(prices: pd.DataFrame, lookback: int = 12) -> pd.DataFrame:
    month = prices.index.to_period("M")
    # Exclude the last, possibly incomplete month. All signals are filled on the next session.
    month_ends = prices.loc[np.r_[month[:-1] != month[1:], False]]
    return month_ends.pct_change(lookback).dropna()


def momentum_targets(
    returns: pd.DataFrame, risk: list[str], *, top: int | None, bill_filter: bool,
) -> pd.DataFrame:
    targets = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    slots = top if top is not None else len(risk)
    for date, momentum in returns.iterrows():
        eligible = momentum[risk]
        if bill_filter:
            eligible = eligible[eligible > momentum["BIL"]]
        selected = eligible.nlargest(slots, keep="first").index
        targets.loc[date, selected] = 1 / slots
        if len(selected) < slots:
            # Highest trailing return wins among bonds, gold, and Treasury bills.
            defensive_asset = momentum[DEFENSE].idxmax()
            targets.loc[date, defensive_asset] = (slots - len(selected)) / slots
    return targets


def benchmark_targets(returns: pd.DataFrame, assets: list[str], *, monthly: bool) -> pd.DataFrame:
    dates = returns.index if monthly else pd.DatetimeIndex([START])
    targets = pd.DataFrame(0.0, index=dates, columns=returns.columns)
    targets.loc[:, assets] = 1 / len(assets)
    return targets


def volatility_targets(prices: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    # A 63-session volatility estimate for an equal-weight basket. Limit
    # exposure to 100% and put unused weight into bills. This is an exposure
    # rule inspired by volatility management, not the published factor model.
    daily_basket_return = prices[RISK].pct_change().mean(axis=1)
    annual_volatility = daily_basket_return.rolling(63).std() * np.sqrt(252)
    exposure = (0.12 / annual_volatility.loc[dates]).clip(upper=1)
    targets = pd.DataFrame(0.0, index=dates, columns=prices.columns)
    for ticker in RISK:
        targets[ticker] = exposure / len(RISK)
    targets["BIL"] = 1 - exposure
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/monthly-multiasset-momentum.html"))
    args = parser.parse_args()
    prices = load_prices(args.prices)
    returns = month_end_returns(prices)
    balanced = benchmark_targets(returns, ["SPY", "IEF"], monthly=True)
    balanced[["SPY", "IEF"]] = [0.6, 0.4]
    targets = {
        "SPY buy and hold": benchmark_targets(returns, ["SPY"], monthly=False),
        "QQQ buy and hold": benchmark_targets(returns, ["QQQ"], monthly=False),
        "Equal-weight 7 risk ETFs": benchmark_targets(returns, RISK, monthly=True),
        "Equal-weight all 10 ETFs": benchmark_targets(returns, UNIVERSE, monthly=True),
        "60/40 SPY/Treasuries": balanced,
        "Top 3 without a filter": momentum_targets(returns, RISK, top=3, bill_filter=False),
        "Top 3 with a bill hurdle": momentum_targets(returns, RISK, top=3, bill_filter=True),
        "Filter each of 7 sleeves": momentum_targets(returns, RISK, top=None, bill_filter=True),
        "Volatility-managed risk basket": volatility_targets(prices, returns.index),
    }
    curves = {}
    rows = {}
    for name, weights in targets.items():
        nav, orders = simulate(prices, weights, start=START, end=END)
        curves[name] = nav
        annual, max_dd = summary(nav, INITIAL_CAPITAL, START)
        first_half, _ = summary(nav.loc[:MIDPOINT], INITIAL_CAPITAL, START)
        second_half, _ = summary(nav.loc[MIDPOINT:], nav.loc[MIDPOINT], MIDPOINT)
        return_2022 = nav.loc[:"2022-12-31"].iloc[-1] / nav.loc[:"2021-12-31"].iloc[-1] - 1
        rows[name] = [f"{annual:.2%}", f"{max_dd:.2%}", f"{first_half:.2%}", f"{second_half:.2%}",
                      f"{return_2022:.2%}", f"${nav.iloc[-1]:,.0f}", str(orders)]
    results = pd.DataFrame.from_dict(
        rows, orient="index",
        columns=["CAGR", "Max DD", "First 5Y CAGR", "Last 5Y CAGR", "2022", "Ending value", "Orders"],
    )
    print(results.to_string())

    # Change one assumption at a time; do not use these runs to select a winner.
    print("\nTop-3 hurdle rule sensitivity")
    for label, scores, risk in [
        ("Exclude QQQ", returns, [ticker for ticker in RISK if ticker != "QQQ"]),
        ("6-month momentum", month_end_returns(prices, 6), RISK),
        ("9-month momentum", month_end_returns(prices, 9), RISK),
    ]:
        weights = momentum_targets(scores, risk, top=3, bill_filter=True)
        nav, orders = simulate(prices, weights, start=START, end=END)
        annual, max_dd = summary(nav, INITIAL_CAPITAL, START)
        print(f"{label}: CAGR {annual:.2%}, max drawdown {max_dd:.2%}, {orders} orders")
    top_three = targets["Top 3 with a bill hurdle"].loc[START:END]
    print("\nAverage month-end target weights for the Top 3 with a bill hurdle")
    print(top_three.mean().sort_values(ascending=False).map("{:.1%}".format).to_string())
    write_report(
        args.out, curves, results, title="Ten ETF momentum study · 2016–2026",
        methods=("Month-end signals, next close fills, 5 bp per ETF order, before taxes. "
                 "Momentum uses 12-month returns; volatility rule targets 12% without leverage."),
    )
    print(f"Chart written to {args.out}")


if __name__ == "__main__":
    main()
