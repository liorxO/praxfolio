# QuantCadence

A trading strategy backtesting toolkit, built step by step.
Current step: fetch ticker prices at a configurable time range and resolution, and view them as interactive charts.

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
