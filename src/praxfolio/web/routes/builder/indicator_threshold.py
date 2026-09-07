from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from starlette.datastructures import FormData

from ...dependencies import require_login
from ...forms import nest_form
from ...templating import templates
from .shared import get_str

STRATEGY_TYPE = "indicator-threshold"
LABEL = "Indicator Threshold"
TEMPLATE = "strategies/forms/_indicator_threshold.html"

router = APIRouter()


def has_unsupported_groups(params: dict) -> bool:
    """True if buy_conditions/sell_conditions contain an {"or": [...]}/
    {"and": [...]} nested-boolean group (see strategies/conditions.py's
    OrGroup/AndGroup) -- this builder only edits a flat list of plain
    IndicatorRequirements per side (see parse_params's own docstring in the
    plan), so a hand-written YAML config using or/and groups can be
    imported and RUN, but the edit page falls back to a read-only params
    view for it rather than risk silently dropping the grouped structure on
    save (see routes/strategies.py's update_strategy)."""
    for side in ("buy_conditions", "sell_conditions"):
        for item in params.get(side, []) or []:
            if "or" in item or "and" in item:
                return True
    return False


def coerce_condition(raw: dict) -> dict:
    condition = raw.get("condition") or "above"
    value_raw = raw.get("value")
    is_slope = condition in ("positive-slope", "negative-slope")
    return {
        "condition": condition,
        "value": None if is_slope or not value_raw else float(value_raw),
        "confirm_bars": int(raw.get("confirm_bars") or 1),
        "prior_confirm_bars": int(raw.get("prior_confirm_bars") or 0),
        # Checkboxes submit nothing at all when unchecked -- absence must be
        # read as False here, never left to Condition's own `enabled: bool =
        # True` dataclass default, or an unchecked box would silently do
        # nothing.
        "sustained": raw.get("sustained") is not None,
        "enabled": raw.get("enabled") is not None,
    }


def _coerce_requirement(raw: dict) -> dict:
    require_raw = raw.get("require") or []
    if isinstance(require_raw, dict):
        require_raw = [require_raw]
    return {
        "indicator": raw.get("indicator") or "rsi",
        "indicator_period": int(raw.get("indicator_period") or 14),
        "require": [coerce_condition(c) for c in require_raw],
        "enabled": raw.get("enabled") is not None,
        "show_on_chart": raw.get("show_on_chart") is not None,
    }


def parse_params(form: FormData) -> dict:
    return {
        "buy_conditions": [_coerce_requirement(r) for r in nest_form(form, "buy_conditions")],
        "buy_combine": get_str(form, "buy_combine", "all"),
        "sell_conditions": [_coerce_requirement(r) for r in nest_form(form, "sell_conditions")],
        "sell_combine": get_str(form, "sell_combine", "all"),
    }


@router.get("/strategies/builder/indicator-threshold/requirement-row")
def requirement_row(request: Request, side: str, index: int, user=Depends(require_login)):
    return templates.TemplateResponse(
        request, "strategies/partials/_indicator_requirement_row.html", {"side": side, "index": index, "req": {}}
    )
