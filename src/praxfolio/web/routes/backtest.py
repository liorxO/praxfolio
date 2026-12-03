from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session as DBSession

from ..db import get_db
from ..dependencies import require_login
from ..models import BacktestRun, Strategy, User
from ..paths import user_reports_dir
from ..reports import run_backtest
from ..report_theme import themed_report_html
from ..templating import templates
from .builder import shared

router = APIRouter()


def _get_owned_strategy(db: DBSession, user: User, strategy_id: int) -> Strategy | None:
    return db.query(Strategy).filter(Strategy.id == strategy_id, Strategy.user_id == user.id).first()


def _get_owned_run(db: DBSession, user: User, run_id: int) -> BacktestRun | None:
    return db.query(BacktestRun).filter(BacktestRun.id == run_id, BacktestRun.user_id == user.id).first()


@router.get("/strategies/{strategy_id}/run")
def run_form(
    request: Request, strategy_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)
):
    strategy = _get_owned_strategy(db, user, strategy_id)
    if strategy is None:
        raise HTTPException(status_code=404)
    return templates.TemplateResponse(
        request, "backtest/run_form.html", {"user": user, "strategy": strategy, "config": strategy.config_json}
    )


@router.post("/strategies/{strategy_id}/run")
async def run_strategy(
    request: Request, strategy_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)
):
    strategy = _get_owned_strategy(db, user, strategy_id)
    if strategy is None:
        raise HTTPException(status_code=404)
    form = await request.form()
    overrides = shared.parse_backtest_defaults(form)
    run = run_backtest(db, user.id, strategy, overrides)
    if run.status != "success":
        return templates.TemplateResponse(
            request,
            "backtest/run_form.html",
            {"user": user, "strategy": strategy, "config": strategy.config_json, "error": run.error_message},
            status_code=400,
        )
    return RedirectResponse(url=f"/runs/{run.id}", status_code=303)


@router.get("/runs")
def list_runs(request: Request, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    runs = db.query(BacktestRun).filter(BacktestRun.user_id == user.id).order_by(BacktestRun.started_at.desc()).all()
    return templates.TemplateResponse(request, "backtest/run_history.html", {"user": user, "runs": runs})


@router.get("/runs/{run_id}")
def view_run(request: Request, run_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    run = _get_owned_run(db, user, run_id)
    if run is None:
        raise HTTPException(status_code=404)
    if run.status != "success" or not run.report_path:
        # A failed run has no report file -- send back to the history list,
        # which shows the error message inline instead.
        return RedirectResponse(url="/runs", status_code=303)
    path = user_reports_dir(user.id) / run.report_path
    if not path.exists():
        raise HTTPException(status_code=404)
    return templates.TemplateResponse(request, "backtest/report.html", {"user": user, "run": run})


@router.get("/runs/{run_id}/document", response_class=HTMLResponse)
def view_run_document(run_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    run = _get_owned_run(db, user, run_id)
    if run is None:
        raise HTTPException(status_code=404)
    if run.status != "success" or not run.report_path:
        raise HTTPException(status_code=404)
    directory = user_reports_dir(user.id).resolve()
    path = (directory / run.report_path).resolve()
    if path.parent != directory or not path.is_file():
        raise HTTPException(status_code=404)
    return HTMLResponse(themed_report_html(path.read_text()), headers={"Cache-Control": "no-store", "X-Frame-Options": "SAMEORIGIN"})


@router.post("/runs/{run_id}/delete")
def delete_run(run_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    run = _get_owned_run(db, user, run_id)
    if run is None:
        raise HTTPException(status_code=404)
    report_path = run.report_path
    db.delete(run)
    db.commit()
    if report_path:
        directory = user_reports_dir(user.id).resolve()
        path = (directory / report_path).resolve()
        # Only remove files from this user's report directory, never a symlink target.
        if path.parent == directory and not (directory / report_path).is_symlink():
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logging.getLogger(__name__).warning("Could not remove report for deleted run %s", run_id, exc_info=True)
    return RedirectResponse(url="/runs", status_code=303)
