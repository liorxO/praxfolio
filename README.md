# QuantCadence

A trading strategy backtesting toolkit, built step by step.
Current step: backtest a trading strategy (SMA threshold/confirmation, long-only) with realistic broker fees, comparing it against buy & hold and a market-index benchmark.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Usage

```bash
# Daily candlestick chart
qc show AAPL --start 2024-01-01

# Add a volume subplot below the price
qc show AAPL --start 2024-01-01 --volume

# Compare several tickers (close-price overlay)
qc show AAPL MSFT GOOG --start 2024-01-01

# Intraday resolution (1d, 1h, 30m, 15m, 5m, 1m)
qc show AAPL --start 2026-06-20 --resolution 15m

# Overlay a 20/50-day SMA and 20-day Bollinger Bands (single symbol only)
qc show AAPL --start 2024-01-01 --sma 20 --sma 50 --bbands 20
```

Charts are written to `charts/` as self-contained HTML and opened in the browser (use `--no-open` to skip). Data comes from Yahoo Finance on demand — nothing is stored locally.

Filenames encode symbol(s), resolution, actual bar date range, and any indicators, e.g. `AAPL_1d_2024-01-02_2026-07-02_sma20-sma50-bbands20.html` — so you can tell what a chart holds without opening it.

### Backtesting

```bash
# Backtest an SMA-threshold strategy: long when price confirms 2%+ above a
# 20-day SMA for 3 consecutive days, exit on the mirrored sell condition or
# an 8% stop-loss. Compared against buy & hold of the same symbols and SPY.
qc backtest sma-threshold AAPL MSFT --start 2024-01-01 \
    --window 20 --buy-confirm-days 3 --sell-confirm-days 3 \
    --buy-threshold-percent 2 --sell-threshold-percent 2 --stop-loss-percent 8 \
    --commission ibkr-fixed

# Same run, driven by a config file instead of flags -- the file fully
# specifies the strategy, universe, capital, and commission, so it can be
# reused as-is for a future live-trading process, not just this backtest.
qc backtest --config strategy.toml
```

See `--help` for the full set of strategy/commission/benchmark options.
Fee schedules (`--commission alpaca|ibkr-fixed|ibkr-tiered|zero`, or a custom
per-share/percentage rate) use researched real broker numbers, plus
mandatory US SEC/FINRA regulatory sell fees by default (`--no-regulatory-fees`
to disable). The resulting chart is a full report: a strategy-vs-benchmark
metrics table, equity curves with hoverable buy/sell/stop-loss markers
explaining each trade, and a drawdown panel.
