from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config

# Relative to cwd, same convention as WEB_DATA_DIR (see db.py) -- `pf serve`/
# `pf web create-user` are expected to run from the repo root.
ALEMBIC_INI = Path.cwd() / "alembic.ini"


def upgrade_to_head() -> None:
    """Applies any pending Alembic migrations. Called automatically by
    `pf serve` and `pf web create-user` so the schema is never stale --
    there's exactly one developer/deployment target today, so a separate
    manual `alembic upgrade head` step would only add friction."""
    cfg = Config(str(ALEMBIC_INI))
    command.upgrade(cfg, "head")
