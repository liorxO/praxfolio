from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session as DBSession

from .db import get_db
from .models import User, UserSession
from .security import SESSION_COOKIE_NAME, get_or_create_secret_key, unsign_session_id


def get_current_user(request: Request, db: DBSession = Depends(get_db)) -> User | None:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    session_id = unsign_session_id(token, get_or_create_secret_key())
    if session_id is None:
        return None
    session = db.get(UserSession, session_id)
    if session is None:
        return None
    expires_at = session.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at < datetime.now(timezone.utc):
        return None
    user = db.get(User, session.user_id)
    if user is None or not user.is_active:
        return None
    session.last_seen_at = datetime.now(timezone.utc)
    db.commit()
    return user


def require_login(request: Request, user: User | None = Depends(get_current_user)) -> User:
    if user is None:
        # A plain redirect (not a JSON 401) -- every route in this app is a
        # browser page, not a JSON API, so an unauthenticated visit should
        # land back on the login form, not an error screen.
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            headers={"Location": f"/login?next={request.url.path}"},
        )
    return user
