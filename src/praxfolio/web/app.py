from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .migrate import upgrade_to_head
from .routes import auth, backtest, charts, pages, strategies
from .routes.builder import indicator_threshold, tactical_allocation
from .templating import STATIC_DIR


def create_app() -> FastAPI:
    upgrade_to_head()

    app = FastAPI(title="praxfolio")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.include_router(auth.router)
    app.include_router(pages.router)
    app.include_router(strategies.router)
    app.include_router(indicator_threshold.router)
    app.include_router(tactical_allocation.router)
    app.include_router(backtest.router)
    app.include_router(charts.router)
    return app
