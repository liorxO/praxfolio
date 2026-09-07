from __future__ import annotations

from starlette.datastructures import FormData

from .shared import get_float, get_int

STRATEGY_TYPE = "sma-threshold"
LABEL = "SMA Threshold"
TEMPLATE = "strategies/forms/_sma_threshold.html"


def parse_params(form: FormData) -> dict:
    params: dict = {
        "window": get_int(form, "window") or 20,
        "buy_confirm_days": get_int(form, "buy_confirm_days") or 3,
        "sell_confirm_days": get_int(form, "sell_confirm_days") or 3,
        "buy_threshold_percent": get_float(form, "buy_threshold_percent") or 2.0,
        "sell_threshold_percent": get_float(form, "sell_threshold_percent") or 2.0,
    }
    positive_slope_window = get_int(form, "positive_slope_window")
    if positive_slope_window is not None:
        params["positive_slope_window"] = positive_slope_window
    return params
