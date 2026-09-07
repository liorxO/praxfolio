from __future__ import annotations

from starlette.datastructures import FormData


def get_str(form: FormData, key: str, default: str | None = None) -> str | None:
    value = form.get(key)
    if value is None:
        return default
    value = str(value).strip()
    return value if value else default


def get_float(form: FormData, key: str) -> float | None:
    value = get_str(form, key)
    return float(value) if value is not None else None


def get_int(form: FormData, key: str) -> int | None:
    value = get_str(form, key)
    return int(value) if value is not None else None


def get_list(form: FormData, key: str) -> list[str]:
    raw = get_str(form, key, "") or ""
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_engine_params(form: FormData) -> dict:
    """Builds the [stop]/[reentry_policy] portion of the config dict from
    the shared _engine_params.html partial's fields -- same shape
    backtest.config.config_from_dict() already expects (see cli.py's own
    flag-mode wiring at ~lines 366-451 for the field vocabulary this
    mirrors). Shared by every strategy type's create/update flow."""
    trailing_mode = get_str(form, "trailing_stop_mode")
    trailing: dict = {"enabled": trailing_mode is not None}
    if trailing_mode:
        trailing.update(
            mode=trailing_mode,
            percent=get_float(form, "trailing_stop_percent"),
            atr_period=get_int(form, "trailing_stop_atr_period") or 22,
            atr_multiplier=get_float(form, "trailing_stop_atr_multiplier") or 3.0,
            price_rise_percent=get_float(form, "trailing_stop_price_rise_percent"),
            stop_rise_percent=get_float(form, "trailing_stop_stop_rise_percent"),
            milestone_size_percent=get_float(form, "trailing_stop_milestone_size_percent"),
            stop_above_prev_milestone_percent=get_float(form, "trailing_stop_stop_above_prev_milestone_percent"),
        )

    stop_loss_percent = get_float(form, "stop_loss_percent")
    entry: dict = {"enabled": stop_loss_percent is not None}
    if stop_loss_percent is not None:
        guard_min = get_float(form, "early_profit_guard_min_gain_percent")
        guard_stop = get_float(form, "early_profit_guard_stop_above_entry_percent")
        entry.update(
            # --stop-loss-percent takes a positive magnitude in the form
            # (same CLI convention as cli.py) -- flipped here to the signed
            # offset EntryStop.percent actually stores, same as cli.py does.
            percent=-stop_loss_percent,
            early_profit_guard={
                "enabled": guard_min is not None and guard_stop is not None,
                "min_gain_percent": guard_min,
                "stop_above_entry_percent": guard_stop,
            },
        )

    reentry_policy = {
        "name": get_str(form, "reentry_policy_name", "always"),
        "cooldown_bars": get_int(form, "reentry_cooldown_bars"),
        "reentry_buffer_percent": get_float(form, "reentry_buffer_percent"),
        "milestones_back": get_int(form, "reentry_recovery_milestones_back") or 0,
        "enabled": True,
    }

    return {"stop": {"enabled": True, "trailing": trailing, "entry": entry}, "reentry_policy": reentry_policy}


def parse_backtest_defaults(form: FormData) -> dict:
    """Builds the [backtest]/[commission]/[contribution] portion, mirroring
    _fetch_universe's/cli.py's own backtest-level flags."""
    backtest = {
        "symbols": [s.upper() for s in get_list(form, "symbols")],
        "start": get_str(form, "start"),
        "end": get_str(form, "end"),
        "resolution": get_str(form, "resolution", "1d"),
        "capital": get_float(form, "capital") or 100_000.0,
        "fill_timing": get_str(form, "fill_timing", "close"),
        "allow_fractional_shares": form.get("allow_fractional_shares") is not None,
        "cash_yield_percent": get_float(form, "cash_yield_percent"),
        "benchmarks": get_list(form, "benchmarks") or ["SPY"],
    }

    commission = {
        "preset": get_str(form, "commission_preset", "alpaca"),
        "rate": get_float(form, "commission_rate"),
        "minimum": get_float(form, "commission_minimum") or 0.0,
        "maximum_percent_of_trade": get_float(form, "commission_max_percent_of_trade"),
        "include_regulatory_fees": form.get("no_regulatory_fees") is None,
    }

    contribution_amount = get_float(form, "contribution_amount")
    contribution = {
        "amount": contribution_amount,
        "frequency": get_str(form, "contribution_frequency", "monthly"),
        "enabled": contribution_amount is not None,
    }

    return {"backtest": backtest, "commission": commission, "contribution": contribution}
