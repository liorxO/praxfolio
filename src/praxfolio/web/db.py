from __future__ import annotations

from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

# Relative to the current working directory, same convention as the CLI's
# own `charts/`/`reports/` output directories (see cli.py's `out` option) --
# `pf serve`/`pf web create-user`/`alembic` are all expected to run from the
# repo root, same as `pf backtest`/`pf show` already are.
WEB_DATA_DIR = Path.cwd() / "web_data"
DB_PATH = WEB_DATA_DIR / "praxfolio.db"


class Base(DeclarativeBase):
    pass


def _make_engine():
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})


engine = _make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
