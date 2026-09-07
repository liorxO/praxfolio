from __future__ import annotations

from pathlib import Path

from .db import WEB_DATA_DIR


def user_reports_dir(user_id: int) -> Path:
    d = WEB_DATA_DIR / "users" / str(user_id) / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def user_charts_dir(user_id: int) -> Path:
    d = WEB_DATA_DIR / "users" / str(user_id) / "charts"
    d.mkdir(parents=True, exist_ok=True)
    return d
