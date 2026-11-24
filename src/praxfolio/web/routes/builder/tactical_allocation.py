from __future__ import annotations

import re
from typing import Literal
from praxfolio.strategies.state_config import normalize_state_params

from fastapi import APIRouter, Depends, Request
from starlette.datastructures import FormData

from ...dependencies import require_login
from ...forms import nest_form
from ...templating import templates
from .indicator_threshold import coerce_condition
from .shared import get_float, get_int, get_str

STRATEGY_TYPE = "tactical-allocation"
LABEL = "Tactical Allocation"
TEMPLATE = "strategies/forms/_tactical_allocation.html"

router = APIRouter()


def _split_symbols(raw: str | None) -> list[str]:
    return [s.strip().upper() for s in (raw or "").split(",") if s.strip()]


def _coerce_gate(raw: dict) -> dict:
    kind = raw.get("kind") or "single"
    if kind == "compare":
        return {
            "compare": {
                "a": _split_symbols(raw.get("compare_a")),
                "b": _split_symbols(raw.get("compare_b")),
                "window": int(raw.get("compare_window") or 10),
            }
        }
    require = [coerce_condition(c) for c in (raw.get("require") or [])]
    if kind == "macro":
        return {
            "macro": raw.get("macro") or "finra_margin_debt_yoy",
            "require": require,
        }
    if kind == "breadth":
        return {
            "symbols": _split_symbols(raw.get("symbols")),
            "indicator": raw.get("indicator") or "rsi",
            "indicator_period": int(raw.get("indicator_period") or 14),
            "require": require,
        }
    # kind == "single" -- IndicatorRequirement shape; _parse_gate (see
    # strategies/tactical_allocation.py) requires an explicit symbol.
    symbol = (raw.get("symbol") or "").strip().upper()
    return {
        "symbol": symbol or None,
        "indicator": raw.get("indicator") or "rsi",
        "indicator_period": int(raw.get("indicator_period") or 14),
        "require": require,
    }


def _coerce_state(raw: dict) -> dict:
    when_raw = raw.get("when") or []
    if isinstance(when_raw, dict):
        when_raw = [when_raw]
    select_raw = raw.get("select") or {}
    return {
        "name": raw.get("name") or "",
        "candidates": _split_symbols(raw.get("candidates")),
        # Always emitted (possibly []) -- an empty `when` list resolves
        # identically to omitting `when` entirely (see
        # TacticalAllocationStrategy.__post_init__: `when = raw.pop("when",
        # None)` then `when_list = when if isinstance(when, list) else
        # [when]` -- an empty list still produces zero gates either way).
        "when": [_coerce_gate(g) for g in when_raw],
        "release": [_coerce_gate(g) for g in (raw.get("release") or [])],
        "select": {
            "direction": select_raw.get("direction") or "strongest",
            "count": int(select_raw.get("count") or 1),
            "window": int(select_raw.get("window") or 10),
        },
    }


def normalize_imported_params(params: dict) -> dict:
    """Reshapes a hand-written YAML's `states` list into the canonical
    shape this builder's own templates render/expect -- specifically
    listifying each state's `when` (YAML allows a bare single gate dict as
    shorthand for a one-element list -- see
    strategies/tactical_allocation.py's own `when_list = when if
    isinstance(when, list) else [when]` -- but _state_row.html always
    iterates `when` as a list). Values coming from YAML are already
    correctly typed (real floats/ints/bools, not raw form strings), so
    unlike parse_params this only reshapes structure, never coerces types."""
    return normalize_state_params(params)


def parse_params(form: FormData) -> dict:
    states = nest_form(form, "states")
    if form.get("state_order") is not None:
        indices = sorted({int(m.group(1)) for key in form for m in [re.match(r"^states\[(\d+)\]", key)] if m}, key=int)
        raw_order = str(form.get("state_order") or "")
        order = [int(part) for part in raw_order.split(",") if part]
        if len(order) != len(indices) or set(order) != set(indices):
            raise ValueError("State order is out of date. Reload the editor and try again.")
        by_index = dict(zip(indices, states))
        states = [by_index[index] for index in order]
    params = {
        "states": [_coerce_state(s) for s in states],
        "cash_buffer_percent": get_float(form, "cash_buffer_percent") or 0.0,
    }
    # Accept forms opened before the editor upgrade without silently losing their exit.
    if form.get('hibernation_enabled') is not None:
        params['hibernation'] = {'enabled': True,
            'symbol': (get_str(form, 'hibernation_symbol') or 'QQQ').upper(),
            'window': get_int(form, 'hibernation_window') or 200,
            'threshold_percent': get_float(form, 'hibernation_threshold_percent') if form.get('hibernation_threshold_percent') else 40.0}
    return normalize_state_params(params)


@router.get("/strategies/builder/tactical-allocation/state-row")
def state_row(request: Request, index: int, user=Depends(require_login)):
    return templates.TemplateResponse(request, "strategies/partials/_state_row.html", {"index": index, "state": {}})


@router.get("/strategies/builder/tactical-allocation/gate-row")
def gate_row(request: Request, state_index: int, gate_index: int, gate_group: Literal["when", "release"] = "when", user=Depends(require_login)):
    return templates.TemplateResponse(
        request,
        "strategies/partials/_gate_row.html",
        {"state_index": state_index, "gate_index": gate_index, "gate": {}, "kind": "single", "gate_group": gate_group},
    )


@router.get("/strategies/builder/tactical-allocation/gate-kind-fields")
def gate_kind_fields(request: Request, state_index: int, gate_index: int, kind: str = "single", gate_group: Literal["when", "release"] = "when", user=Depends(require_login)):
    return templates.TemplateResponse(
        request,
        "strategies/partials/_gate_kind_fields.html",
        {"state_index": state_index, "gate_index": gate_index, "gate": {}, "kind": kind, "gate_group": gate_group},
    )
