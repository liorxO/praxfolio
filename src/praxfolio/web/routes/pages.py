from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from ..dependencies import require_login
from ..models import User
from ..templating import templates

router = APIRouter()


@router.get("/")
def dashboard(request: Request, user: User = Depends(require_login)):
    return templates.TemplateResponse(request, "dashboard.html", {"user": user})
