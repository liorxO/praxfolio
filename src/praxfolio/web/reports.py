from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session as DBSession

from praxfolio.backtest import BacktestEngine, config_from_dict, fetch_universe, parse_benchmark_spec
from praxfolio.charts import EquityChart
from praxfolio.data import DataSourceError, YahooDataSource
from praxfolio.strategies import resolve_strategy

from .models import BacktestRun, Strategy
from .paths import user_reports_dir


def _resolve_benchmarks(raw_specs: list[str]):
    """Mirrors cli.py's own _resolve_benchmarks (kept as a small separate
    copy, not an import from cli.py, so this module never pulls in Typer/
    Rich console machinery into a web request path) -- parses
    backtest.benchmarks strings into BenchmarkSpecs, plus the union of real
    ticker symbols they reference and which of those need warmup (used in a
    mode="strategy" spec)."""
    specs = [parse_benchmark_spec(raw) for raw in raw_specs]
    external_symbols = sorted({sym for spec in specs for sym in (spec.symbols or ())})
    warmup_symbols = {sym for spec in specs if spec.mode == "strategy" for sym in (spec.symbols or ())}
    return specs, external_symbols, warmup_symbols


def _merge_run_overrides(saved_config: dict, overrides: dict) -> dict:
    """Shallow-merges run-form overrides over the saved strategy's own
    backtest/commission/contribution tables -- only those three are
    overridable per-run (see routes/backtest.py's run form); strategy/stop/
    reentry_policy always come from the saved strategy unchanged."""
    merged = dict(saved_config)
    for key in ("backtest", "commission", "contribution"):
        if key in overrides:
            merged[key] = {**merged.get(key, {}), **overrides[key]}
    return merged


def inject_back_banner(path: Path, back_url: str) -> None:
    """Adds a small "back to praxfolio" banner right after <body> in an
    already-written self-contained report/chart file, without touching
    charts/equity.py's or charts/price.py's own chart-building code at all
    -- both produce a genuinely complete standalone page (own CSS reset,
    fonts, theme-toggle JS, document-level event listeners), so a
    string-insert here is far safer than trying to make either "app
    chrome"-aware. Shared by run reports (back_url="/runs") and price
    charts (back_url="/charts")."""
    html = path.read_text()
    marker_idx = html.find("<body")
    if marker_idx == -1:
        return
    close_idx = html.find(">", marker_idx)
    if close_idx == -1:
        return
    banner = (
        '<div style="position:sticky;top:0;z-index:9999;background:#17171a;color:#f0f0f2;'
        'padding:8px 16px;font:14px -apple-system,BlinkMacSystemFont,sans-serif;">'
        f'<a href="{back_url}" style="color:#7ba1f4;text-decoration:none;">← Back to praxfolio</a>'
        "</div>"
    )
    insert_at = close_idx + 1
    path.write_text(html[:insert_at] + banner + html[insert_at:])


def run_backtest(db: DBSession, user_id: int, strategy: Strategy, overrides: dict) -> BacktestRun:
    """Synchronously runs one backtest for `strategy` (a saved Strategy row),
    with `overrides` shallow-merged over its saved backtest/commission/
    contribution config -- the whole POST /strategies/{id}/run request,
    start to finish. Always returns a persisted BacktestRun row (status
    'success' or 'failed'); never raises -- a fetch/validation/engine error
    becomes a failed row with error_message set instead of an exception, so
    the caller route never needs its own try/except around this."""
    merged_config = _merge_run_overrides(strategy.config_json, overrides)
    started_at = datetime.now(timezone.utc)

    try:
        cfg = config_from_dict(merged_config)
        # A strategy with its own fixed_universe (e.g. composer-the-holy-
        # grail) may have been saved with no explicit symbols -- same
        # fallback cli.py's own flag-mode uses.
        symbols = cfg.symbols or (resolve_strategy(cfg.strategy_name).fixed_universe or [])
        if not symbols:
            raise ValueError("No symbols to backtest -- set symbols on this strategy, or use a fixed-universe strategy type")

        source = YahooDataSource()
        warmup_bars = max(
            cfg.strategy.warmup_bars,
            cfg.strategy.trailing_stop.warmup_bars if cfg.strategy.trailing_stop is not None else 0,
        )
        benchmark_specs, external_benchmark_symbols, strategy_mode_benchmark_symbols = _resolve_benchmarks(
            cfg.benchmark_symbols
        )
        universe, benchmark_bars, symbol_info, common_start, _common_end = fetch_universe(
            symbols, cfg.start, cfg.end or datetime.now(), cfg.resolution,
            external_benchmark_symbols, warmup_bars, source, strategy_mode_benchmark_symbols,
        )

        engine = BacktestEngine(
            cfg.strategy, cfg.strategy_name, cfg.commission, cfg.commission_description,
            include_regulatory_fees=cfg.include_regulatory_fees, fill_timing=cfg.fill_timing,
            allow_fractional_shares=cfg.allow_fractional_shares, cash_yield_percent=cfg.cash_yield_percent,
            contribution_amount=cfg.contribution_amount, contribution_frequency=cfg.contribution_frequency,
        )
        result = engine.run(
            universe, initial_capital=cfg.capital, benchmark_bars=benchmark_bars,
            display_start=common_start, benchmark_specs=benchmark_specs,
        )

        finished_at = datetime.now(timezone.utc)
        run = BacktestRun(
            user_id=user_id, strategy_id=strategy.id, strategy_name_snapshot=strategy.name,
            config_json=merged_config, status="success", error_message=None, report_path=None,
            total_return=result.strategy_metrics.total_return, cagr=result.strategy_metrics.cagr,
            sharpe=result.strategy_metrics.sharpe, max_drawdown=result.strategy_metrics.max_drawdown,
            num_trades=result.strategy_trade_statistics.num_trades,
            started_at=started_at, finished_at=finished_at,
            duration_ms=int((finished_at - started_at).total_seconds() * 1000),
        )
        db.add(run)
        db.flush()  # populates run.id without expiring the attributes just set above

        report_path = user_reports_dir(user_id) / f"{run.id}.html"
        EquityChart(result, symbol_info=symbol_info, description=cfg.description).to_html(report_path, open_browser=False)
        inject_back_banner(report_path, "/runs")
        run.report_path = report_path.name
        db.commit()
        return run

    except (ValueError, KeyError, TypeError, DataSourceError, OSError) as exc:
        run = BacktestRun(
            user_id=user_id, strategy_id=strategy.id, strategy_name_snapshot=strategy.name,
            config_json=merged_config, status="failed", error_message=str(exc),
            started_at=started_at, finished_at=datetime.now(timezone.utc),
        )
        db.add(run)
        db.commit()
        return run
