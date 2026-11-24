from __future__ import annotations

import datetime as dt
from datetime import datetime, timezone
from pathlib import Path

import yaml
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session as DBSession

from praxfolio.backtest import config_from_dict

from ..db import get_db
from ..dependencies import require_login
from ..models import Strategy, User
from ..templating import templates
from .builder import composer_holy_grail, indicator_threshold, shared, sma_threshold, tactical_allocation

router = APIRouter()

# Relative to cwd, same convention as WEB_DATA_DIR (see db.py) -- `pf serve`
# is expected to run from the repo root, where examples/ already lives.
EXAMPLES_DIR = Path.cwd() / "examples"

# Every registered strategy TYPE that has a builder module wired up here is
# selectable from "New strategy".
BUILDERS = {
    sma_threshold.STRATEGY_TYPE: sma_threshold,
    composer_holy_grail.STRATEGY_TYPE: composer_holy_grail,
    indicator_threshold.STRATEGY_TYPE: indicator_threshold,
    tactical_allocation.STRATEGY_TYPE: tactical_allocation,
}

TYPE_LABELS = {t: b.LABEL for t, b in BUILDERS.items()}


def _get_owned_strategy(db: DBSession, user: User, strategy_id: int) -> Strategy | None:
    return db.query(Strategy).filter(Strategy.id == strategy_id, Strategy.user_id == user.id).first()


def _build_config_dict(form, strategy_type: str) -> dict:
    builder = BUILDERS[strategy_type]
    return {
        "strategy": {"name": strategy_type, "params": builder.parse_params(form)},
        **shared.parse_engine_params(form),
        **shared.parse_backtest_defaults(form),
        "report": {"description": shared.get_str(form, "report_description")},
    }


def _is_unsupported(strategy_type: str, config: dict) -> bool:
    """True for a strategy whose saved params use a shape this builder
    can't safely round-trip through its own form (today: only
    indicator-threshold's or/and condition groups, see
    indicator_threshold.has_unsupported_groups) -- such a strategy can
    still be run and duplicated, but its params render read-only rather
    than risk silently dropping the unsupported structure on save."""
    if strategy_type == indicator_threshold.STRATEGY_TYPE:
        return indicator_threshold.has_unsupported_groups(config.get("strategy", {}).get("params", {}))
    return False


def _edit_context(
    request: Request, user: User, strategy: Strategy | None, strategy_type: str, config: dict, name: str,
    error: str | None,
) -> dict:
    builder = BUILDERS.get(strategy_type)
    unsupported = _is_unsupported(strategy_type, config)
    return {
        "request": request,
        "user": user,
        "strategy": strategy,
        "strategy_type": strategy_type,
        "builder_template": builder.TEMPLATE if builder and not unsupported else None,
        "unsupported": unsupported,
        "params": tactical_allocation.normalize_imported_params(config.get("strategy", {}).get("params", {})) if strategy_type == tactical_allocation.STRATEGY_TYPE else config.get("strategy", {}).get("params", {}),
        "available_types": list(BUILDERS.keys()),
        "type_labels": TYPE_LABELS,
        "config": config,
        "name": name,
        "error": error,
    }


def _json_safe(value):
    """PyYAML auto-parses bare ISO date-like scalars (e.g. `start:
    2015-01-01`) into real datetime.date/datetime objects, unlike every
    other path into config_json (web forms only ever produce strings) --
    those aren't JSON-serializable for the JSON column, so a hand-written
    YAML file's dates must be stringified before storage. config_from_dict
    itself already tolerates either (it does `datetime.fromisoformat(str(
    bt["start"]))`), so this only matters for storage, not validation."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    return value


def _unique_name(db: DBSession, user: User, base_name: str, suffix_template: str = "{base} ({n})") -> str:
    name = base_name
    n = 1
    while db.query(Strategy).filter(Strategy.user_id == user.id, Strategy.name == name).first() is not None:
        n += 1
        name = suffix_template.format(base=base_name, n=n)
    return name


def _list_examples(user: User, db: DBSession) -> list[dict]:
    existing_names = {s for s, in db.query(Strategy.name).filter(Strategy.user_id == user.id).all()}
    examples: list[dict] = []
    if not EXAMPLES_DIR.is_dir():
        return examples
    for path in sorted(EXAMPLES_DIR.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text()) or {}
            strategy_type = data.get("strategy", {}).get("name", "?")
            description = (data.get("report") or {}).get("description")
        except yaml.YAMLError:
            strategy_type, description = "?", None
        examples.append({
            "filename": path.name,
            "name": path.stem,
            "type_label": TYPE_LABELS.get(strategy_type, strategy_type),
            "description": description,
            "already_imported": path.stem in existing_names,
            "supported": strategy_type in BUILDERS,
        })
    return examples


# --- Static /strategies/... routes, registered before the dynamic
# /strategies/{strategy_id}... ones below -- FastAPI/Starlette match routes
# in registration order, and {strategy_id} (typed int) still matches any
# path segment as a raw string before failing type coercion, so a static
# route sharing its segment count (e.g. "import") MUST come first or it
# never gets reached (a POST /strategies/import would 422 trying to parse
# "import" as strategy_id instead).

@router.get("/strategies")
def list_strategies(request: Request, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    strategies = (
        db.query(Strategy).filter(Strategy.user_id == user.id).order_by(Strategy.updated_at.desc()).all()
    )
    return templates.TemplateResponse(
        request, "strategies/list.html", {"user": user, "strategies": strategies, "type_labels": TYPE_LABELS}
    )


@router.get("/strategies/new")
def new_strategy(request: Request, user: User = Depends(require_login)):
    return templates.TemplateResponse(
        request, "strategies/edit.html", _edit_context(request, user, None, "", {}, "", None)
    )


@router.get("/strategies/builder/fields")
def builder_fields(request: Request, strategy_type: str = "", user: User = Depends(require_login)):
    builder = BUILDERS.get(strategy_type)
    if builder is None:
        return HTMLResponse("")
    return templates.TemplateResponse(request, builder.TEMPLATE, {"request": request, "params": {}})


@router.get("/strategies/builder/condition-row")
def condition_row(request: Request, field_prefix: str, cond_index: int, user: User = Depends(require_login)):
    # Shared by every nested builder (indicator-threshold's requirements,
    # tactical-allocation's single/breadth gates) -- one condition-row
    # fragment, parameterized entirely by the caller-supplied field name
    # prefix, rather than one route per nesting context.
    return templates.TemplateResponse(
        request, "strategies/partials/_condition_row.html", {"field_prefix": field_prefix, "cond_index": cond_index, "cond": {}}
    )


@router.get("/strategies/import")
def import_list(request: Request, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    return templates.TemplateResponse(
        request, "strategies/import.html", {"user": user, "examples": _list_examples(user, db), "error": None}
    )


@router.post("/strategies/import")
def import_example(
    request: Request, filename: str = Form(...), user: User = Depends(require_login), db: DBSession = Depends(get_db)
):
    # filename is a plain basename from our own rendered form (see
    # import.html) -- resolved and re-checked against EXAMPLES_DIR anyway
    # so a hand-crafted request can't escape it (e.g. "../pyproject.toml").
    candidate = (EXAMPLES_DIR / filename).resolve()
    if candidate.parent != EXAMPLES_DIR.resolve() or candidate.suffix != ".yaml" or not candidate.is_file():
        raise HTTPException(status_code=404)

    data = _json_safe(yaml.safe_load(candidate.read_text()) or {})
    strategy_type = data.get("strategy", {}).get("name")
    if strategy_type not in BUILDERS:
        return templates.TemplateResponse(
            request,
            "strategies/import.html",
            {"user": user, "examples": _list_examples(user, db), "error": f"'{filename}' uses an unsupported strategy type"},
            status_code=400,
        )

    try:
        config_from_dict(data)  # same validation a hand-written YAML file goes through
    except (ValueError, KeyError, TypeError) as exc:
        return templates.TemplateResponse(
            request,
            "strategies/import.html",
            {"user": user, "examples": _list_examples(user, db), "error": f"'{filename}' failed to validate: {exc}"},
            status_code=400,
        )

    if strategy_type == tactical_allocation.STRATEGY_TYPE:
        data = dict(data)
        data["strategy"] = dict(data["strategy"])
        data["strategy"]["params"] = tactical_allocation.normalize_imported_params(data["strategy"].get("params", {}))

    name = _unique_name(db, user, candidate.stem)
    now = datetime.now(timezone.utc)
    strategy = Strategy(
        user_id=user.id, name=name, strategy_type=strategy_type, config_json=data, created_at=now, updated_at=now
    )
    db.add(strategy)
    db.commit()
    return RedirectResponse(url=f"/strategies/{strategy.id}/edit", status_code=303)


@router.post("/strategies")
async def create_strategy(request: Request, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    form = await request.form()
    name = shared.get_str(form, "name") or ""
    strategy_type = shared.get_str(form, "strategy_type") or ""
    config: dict = {}
    error: str | None = None

    if not name:
        error = "Name is required"
    elif strategy_type not in BUILDERS:
        error = "Choose a strategy type"
    elif db.query(Strategy).filter(Strategy.user_id == user.id, Strategy.name == name).first() is not None:
        error = f"You already have a strategy named '{name}'"
    else:
        config = _build_config_dict(form, strategy_type)
        try:
            config_from_dict(config)  # same validation a hand-written YAML file goes through
        except (ValueError, KeyError, TypeError) as exc:
            error = str(exc)

    if error is not None:
        return templates.TemplateResponse(
            request,
            "strategies/edit.html",
            _edit_context(request, user, None, strategy_type, config, name, error),
            status_code=400,
        )

    now = datetime.now(timezone.utc)
    strategy = Strategy(
        user_id=user.id, name=name, strategy_type=strategy_type, config_json=config, created_at=now, updated_at=now
    )
    db.add(strategy)
    db.commit()
    return RedirectResponse(url=f"/strategies/{strategy.id}/edit", status_code=303)


# --- Dynamic /strategies/{strategy_id}... routes.

@router.get("/strategies/{strategy_id}/edit")
def edit_strategy(
    request: Request, strategy_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)
):
    strategy = _get_owned_strategy(db, user, strategy_id)
    if strategy is None:
        raise HTTPException(status_code=404)
    return templates.TemplateResponse(
        request,
        "strategies/edit.html",
        _edit_context(request, user, strategy, strategy.strategy_type, strategy.config_json, strategy.name, None),
    )


@router.post("/strategies/{strategy_id}")
async def update_strategy(
    request: Request, strategy_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)
):
    strategy = _get_owned_strategy(db, user, strategy_id)
    if strategy is None:
        raise HTTPException(status_code=404)

    form = await request.form()
    name = shared.get_str(form, "name") or strategy.name
    # strategy_type is locked after creation -- the edit form never submits
    # it (see strategies/edit.html), so the saved type is always reused.
    strategy_type = strategy.strategy_type
    error: str | None = None

    if name != strategy.name and (
        db.query(Strategy).filter(Strategy.user_id == user.id, Strategy.name == name).first() is not None
    ):
        error = f"You already have a strategy named '{name}'"
        config = strategy.config_json
    else:
        config = _build_config_dict(form, strategy_type)
        if _is_unsupported(strategy_type, strategy.config_json):
            # The params form was never rendered for this strategy (see
            # _edit_context's builder_template=None) -- whatever
            # _build_config_dict just parsed from the (absent) params
            # fields would silently drop the or/and grouping. Keep the
            # originally saved params untouched; only the engine/backtest/
            # commission/contribution/report tables (always rendered,
            # always safe) are actually being edited here.
            config["strategy"]["params"] = strategy.config_json["strategy"]["params"]
        try:
            config_from_dict(config)
        except (ValueError, KeyError, TypeError) as exc:
            error = str(exc)

    if error is not None:
        return templates.TemplateResponse(
            request,
            "strategies/edit.html",
            _edit_context(request, user, strategy, strategy_type, config, name, error),
            status_code=400,
        )

    strategy.name = name
    strategy.config_json = config
    strategy.updated_at = datetime.now(timezone.utc)
    db.commit()
    return RedirectResponse(url=f"/strategies/{strategy.id}/edit", status_code=303)


@router.post("/strategies/{strategy_id}/delete")
def delete_strategy(
    strategy_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)
):
    strategy = _get_owned_strategy(db, user, strategy_id)
    if strategy is not None:
        db.delete(strategy)
        db.commit()
    return RedirectResponse(url="/strategies", status_code=303)


@router.post("/strategies/{strategy_id}/duplicate")
def duplicate_strategy(strategy_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    strategy = _get_owned_strategy(db, user, strategy_id)
    if strategy is None:
        raise HTTPException(status_code=404)
    name = _unique_name(db, user, f"{strategy.name} (copy)", "{base} {n}")
    now = datetime.now(timezone.utc)
    copy = Strategy(
        user_id=user.id, name=name, strategy_type=strategy.strategy_type,
        config_json=dict(strategy.config_json), created_at=now, updated_at=now,
    )
    db.add(copy)
    db.commit()
    return RedirectResponse(url=f"/strategies/{copy.id}/edit", status_code=303)
