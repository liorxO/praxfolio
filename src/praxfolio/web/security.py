from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
from itsdangerous import BadSignature, URLSafeSerializer

from .db import WEB_DATA_DIR

SESSION_COOKIE_NAME = "praxfolio_session"
SESSION_TTL = timedelta(days=30)

_SECRET_KEY_PATH = WEB_DATA_DIR / "secret_key"


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def new_session_id() -> str:
    return secrets.token_urlsafe(32)


def session_expiry() -> datetime:
    return datetime.now(timezone.utc) + SESSION_TTL


def get_or_create_secret_key() -> str:
    """Persisted under web_data/ (gitignored, per-install) so signed session
    cookies survive a `pf serve` restart instead of silently logging
    everyone out every time the process restarts."""
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if _SECRET_KEY_PATH.exists():
        return _SECRET_KEY_PATH.read_text().strip()
    key = secrets.token_urlsafe(48)
    _SECRET_KEY_PATH.write_text(key)
    return key


def _serializer(secret_key: str) -> URLSafeSerializer:
    return URLSafeSerializer(secret_key, salt="praxfolio-session-cookie")


def sign_session_id(session_id: str, secret_key: str) -> str:
    return _serializer(secret_key).dumps(session_id)


def unsign_session_id(token: str, secret_key: str) -> str | None:
    try:
        value = _serializer(secret_key).loads(token)
    except BadSignature:
        return None
    return value if isinstance(value, str) else None
