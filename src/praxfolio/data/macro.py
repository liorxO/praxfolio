from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

_REFERENCE_DIR = Path(__file__).parent / "reference"
_MARGIN_DEBT_CSV = _REFERENCE_DIR / "finra_margin_debt.csv"

# FINRA publishes each reference month's aggregate margin debt "the third
# week of the month following the reference month" (see finra.org/rules-
# guidance/key-topics/margin-accounts/margin-statistics) -- FINRA doesn't
# commit to an exact day, so this is a deliberately late-side estimate
# (the 21st) of that window: backtesting a reference month's figure any
# earlier than this would be lookahead, since the number simply wasn't
# public yet.
_PUBLICATION_LAG_DAYS = 21


def _known_date(year: int, month: int) -> pd.Timestamp:
    """The date a reference month's figure actually became public -- the
    following month, offset by _PUBLICATION_LAG_DAYS. UTC to match
    YahooDataSource's own tz-aware bar index (see YahooDataSource._normalize),
    which is what this series ultimately gets reindexed onto."""
    following_year, following_month = (year, month + 1) if month < 12 else (year + 1, 1)
    return pd.Timestamp(year=following_year, month=following_month, day=1, tz="UTC") + pd.Timedelta(
        days=_PUBLICATION_LAG_DAYS - 1
    )


def _load_finra_margin_debt_levels() -> pd.Series:
    """Debit balances in customers' securities margin accounts ($ millions)
    -- i.e. aggregate US margin debt -- one reading per reference month,
    indexed by the date that reading actually became PUBLIC (see
    _known_date), not the reference month itself.

    Sourced from a one-time download of FINRA's own margin-statistics.xlsx
    (finra.org/rules-guidance/key-topics/margin-accounts/margin-statistics),
    checked in as reference/finra_margin_debt.csv, back to Jan 1997 --
    refresh it via `pf update-margin-debt` once FINRA publishes a new
    month, rather than fetching this live on every backtest run (it only
    changes once a month)."""
    with _MARGIN_DEBT_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = []
    values = []
    for row in rows:
        year, month = (int(p) for p in row["year_month"].split("-"))
        index.append(_known_date(year, month))
        values.append(float(row["margin_debt_millions"]))
    return pd.Series(values, index=pd.DatetimeIndex(index), name="finra_margin_debt").sort_index()


def write_margin_debt_csv(rows: list[tuple[str, int]]) -> None:
    """Overwrites reference/finra_margin_debt.csv with `rows` (year_month,
    margin_debt_millions), sorted ascending -- called by `pf
    update-margin-debt` (cli.py) after it downloads and parses a fresh
    margin-statistics.xlsx from FINRA. Kept here, not in cli.py, so this
    module stays the one place that owns the CSV's own path/shape."""
    with _MARGIN_DEBT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year_month", "margin_debt_millions"])
        w.writerows(sorted(rows, key=lambda r: r[0]))


def _finra_margin_debt_yoy() -> pd.Series:
    """Year-over-year %% growth in aggregate margin debt -- e.g. 50 means
    debt is 50%% higher than the reading 12 reference months earlier. Plain
    shift(12) (not a date-based lookup) is safe here: the source CSV is one
    row per calendar month with no gaps (verified against its own row count
    when it was built), so position 12 back is always exactly a year back.
    Percent units throughout, matching every other %%-based Condition value
    in this codebase (see conditions.py's _PERCENT_INDICATORS)."""
    levels = _load_finra_margin_debt_levels()
    return (levels / levels.shift(12) - 1) * 100


# Registry of named macro series a TacticalAllocationStrategy `when` clause
# can reference via {"macro": "<name>", "require": [...]} -- see _MacroGate
# in strategies/tactical_allocation.py. Deliberately just the one series for
# now (only what the FINRA margin-debt strategy needs); add another entry
# here, not a generic transform framework, if/when a second macro series is
# needed.
MACRO_SERIES = {"finra_margin_debt_yoy": _finra_margin_debt_yoy}

MACRO_LABELS = {"finra_margin_debt_yoy": "FINRA margin debt (YoY)"}


def macro_series_aligned(name: str, calendar: pd.Index) -> pd.Series:
    """The named macro series, forward-filled onto `calendar` from each
    reading's own known-publication date -- every calendar bar sees
    whatever the most RECENTLY PUBLISHED reading was as of that bar's own
    date, never a later one. Uses reindex's own `method="ffill"` (an as-of
    lookup) rather than the two-step `.reindex(calendar).ffill()` idiom
    _BreadthGate/_CompareGate use elsewhere in tactical_allocation.py --
    that idiom only forward-fills gaps in an otherwise-daily calendar (a
    trading holiday one symbol has that another doesn't); here the source
    has ~12 points a YEAR, so almost no calendar date is an exact match to
    begin with and a genuine as-of lookup is needed instead. Calendar bars
    before the series' own first known date come back NaN -- every
    Condition comparison against NaN evaluates False, so a macro gate
    simply never fires that early rather than raising."""
    series = MACRO_SERIES[name]()
    return series.reindex(calendar, method="ffill")
