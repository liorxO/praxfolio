from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session as DBSession

from ..db import get_db
from ..models import User, UserSession
from ..security import (
    SESSION_COOKIE_NAME,
    get_or_create_secret_key,
    new_session_id,
    session_expiry,
    sign_session_id,
    unsign_session_id,
    verify_password,
)
from ..templating import templates

router = APIRouter()


@router.get("/login")
def login_form(request: Request, next: str = "/"):
    return templates.TemplateResponse(request, "auth/login.html", {"error": None, "next": next})


@router.post("/login")
def login_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    next: str = Form("/"),
    db: DBSession = Depends(get_db),
):
    user = db.query(User).filter(User.email == email).first()
    if user is None or not user.is_active or not verify_password(password, user.password_hash):
        return templates.TemplateResponse(
            request,
            "auth/login.html",
            {"error": "Invalid email or password", "next": next},
            status_code=401,
        )

    expires_at = session_expiry()
    session = UserSession(
        id=new_session_id(),
        user_id=user.id,
        created_at=datetime.now(timezone.utc),
        expires_at=expires_at,
    )
    db.add(session)
    db.commit()
    # expires_at/session.id read from the local variables captured above, not
    # the ORM object post-commit -- db.commit() expires instance attributes
    # by default, so re-reading session.expires_at here would trigger a
    # reload from SQLite, which stores DateTime as naive (no tzinfo),
    # breaking the aware-datetime subtraction below.

    token = sign_session_id(session.id, get_or_create_secret_key())
    response = RedirectResponse(url=next or "/", status_code=303)
    response.set_cookie(
        SESSION_COOKIE_NAME,
        token,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        max_age=int((expires_at - datetime.now(timezone.utc)).total_seconds()),
    )
    return response


@router.post("/logout")
def logout(request: Request, db: DBSession = Depends(get_db)):
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if token:
        session_id = unsign_session_id(token, get_or_create_secret_key())
        if session_id:
            db.query(UserSession).filter(UserSession.id == session_id).delete()
            db.commit()
    response = RedirectResponse(url="/login", status_code=303)
    response.delete_cookie(SESSION_COOKIE_NAME)
    return response
