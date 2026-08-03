"""Login and logout."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Form, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from web.config import settings
from web.database import get_session
from web.models import User, utcnow
from web.security import authenticate, get_current_user, record_audit
from web.templating import templates

router = APIRouter(tags=["auth"])


# Kept next to the login view rather than imported from web.seed, so a deployment
# that seeded different accounts can change this in one obvious place. Rendered
# only when APP_ENV is not production.
DEMO_ACCOUNTS = [
    {
        "username": "operator",
        "password": "Operate!2345",
        "role": "operator",
        "label": "Operator",
        "blurb": "Inspect surfaces, see your own history",
    },
    {
        "username": "qa.manager",
        "password": "Review!2345",
        "role": "qa_manager",
        "label": "QA Manager",
        "blurb": "Review verdicts, read plant analytics",
    },
    {
        "username": "admin",
        "password": "Admin!2345",
        "role": "admin",
        "label": "Administrator",
        "blurb": "Manage users, read the audit log",
    },
]


def _safe_next(target: Optional[str]) -> str:
    """Only allow same-site relative redirects.

    Without this check, ``/login?next=https://evil.example`` would turn the login
    form into an open redirect that phishers could point at their own page.
    """
    if not target or not target.startswith("/") or target.startswith("//"):
        return "/dashboard"
    return target


@router.get("/login", response_class=HTMLResponse)
def login_form(
    request: Request,
    next: Optional[str] = None,
    user: Optional[User] = Depends(get_current_user),
) -> HTMLResponse:
    if user is not None:
        return RedirectResponse("/dashboard", status_code=status.HTTP_303_SEE_OTHER)
    return templates.TemplateResponse(
        request,
        "auth/login.html",
        {
            "next": next or "",
            "user": None,
            "demo_accounts": [] if settings.is_production else DEMO_ACCOUNTS,
        },
    )


@router.post("/login", response_class=HTMLResponse)
def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    next: str = Form(""),
    session: Session = Depends(get_session),
) -> HTMLResponse:
    user, reason = authenticate(session, username, password)

    if user is None:
        # Record the attempt against the submitted username even when no such
        # account exists — repeated misses on one name are the signal worth having.
        record_audit(
            session,
            "login_failed",
            username=username.strip().lower()[:64],
            detail=reason,
            request=request,
        )
        session.commit()
        return templates.TemplateResponse(
            request,
            "auth/login.html",
            {
                "error": reason,
                "username": username,
                "next": next,
                "user": None,
                "demo_accounts": [] if settings.is_production else DEMO_ACCOUNTS,
            },
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    # Replace any pre-existing session contents so a fixated session id cannot be
    # reused across the privilege boundary.
    request.session.clear()
    request.session["user_id"] = user.id
    request.session["logged_in_at"] = utcnow().isoformat()

    record_audit(session, "login", user=user, request=request)
    session.commit()

    return RedirectResponse(_safe_next(next), status_code=status.HTTP_303_SEE_OTHER)


@router.post("/logout")
def logout(
    request: Request,
    session: Session = Depends(get_session),
    user: Optional[User] = Depends(get_current_user),
) -> RedirectResponse:
    if user is not None:
        record_audit(session, "logout", user=user, request=request)
        session.commit()
    request.session.clear()
    return RedirectResponse("/", status_code=status.HTTP_303_SEE_OTHER)
