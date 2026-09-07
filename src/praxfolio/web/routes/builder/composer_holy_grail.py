from __future__ import annotations

from starlette.datastructures import FormData

from .shared import get_float, get_int, get_str

STRATEGY_TYPE = "composer-the-holy-grail"
LABEL = "Composer: The Holy Grail"
TEMPLATE = "strategies/forms/_composer_holy_grail.html"

# All 12 fields are optional overrides -- omitted means "use the dataclass
# default" (see strategies/composer_holy_grail.py). fixed_universe (the 6
# traded symbols) is NOT here -- it's a read-only ClassVar, never user-set.
_STR_FIELDS = [
    "regime_symbol",
    "uptrend_symbol",
    "overheat_symbol",
    "bounce_primary_symbol",
    "bounce_secondary_symbol",
    "hedge_symbol_a",
    "hedge_symbol_b",
]
_INT_FIELDS = ["trend_window", "hedge_window", "rsi_period", "relative_strength_window"]
_FLOAT_FIELDS = [
    "rsi_overheat_threshold",
    "rsi_oversold_primary_threshold",
    "rsi_oversold_secondary_threshold",
    "cash_buffer_percent",
]


def parse_params(form: FormData) -> dict:
    params: dict = {}
    for field in _STR_FIELDS:
        value = get_str(form, field)
        if value is not None:
            params[field] = value.upper()
    for field in _INT_FIELDS:
        value = get_int(form, field)
        if value is not None:
            params[field] = value
    for field in _FLOAT_FIELDS:
        value = get_float(form, field)
        if value is not None:
            params[field] = value
    return params
