"""User administration and audit log — Admin only.

Guard rails deliberately built in, because an admin panel that can lock everyone
out is a liability:

* an admin cannot change their own role or deactivate themselves;
* the last remaining active admin cannot be demoted or deactivated;
* users are deactivated, never deleted, so their inspections keep an author and
  the audit trail stays intact.
"""

from __future__ import annotations

import secrets
from typing import List, Optional

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from web.database import get_session
from web.models import AuditLog, Inspection, Role, User
from web.security import hash_password, record_audit, require_admin
from web.services.inference import models_available, pipeline_summary
from web.templating import templates

router = APIRouter(prefix="/admin", tags=["admin"])

MIN_PASSWORD_LENGTH = 10


def _active_admin_count(session: Session, exclude_id: Optional[int] = None) -> int:
    query = (
        select(func.count(User.id))
        .where(User.role == Role.ADMIN)
        .where(User.is_active.is_(True))
    )
    if exclude_id is not None:
        query = query.where(User.id != exclude_id)
    return session.scalar(query) or 0


@router.get("/users", response_class=HTMLResponse)
def list_users(
    request: Request,
    session: Session = Depends(get_session),
    admin: User = Depends(require_admin),
) -> HTMLResponse:
    users = list(session.scalars(select(User).order_by(User.created_at)))

    # Inspection counts per user, so an admin can see who is actually using it.
    counts = dict(
        session.execute(
            select(Inspection.created_by_id, func.count(Inspection.id)).group_by(
                Inspection.created_by_id
            )
        ).all()
    )

    return templates.TemplateResponse(
        request,
        "admin/users.html",
        {
            "user": admin,
            "users": users,
            "counts": counts,
            "roles": list(Role),
            "flash": request.query_params.get("flash"),
            "error": request.query_params.get("error"),
        },
    )


@router.post("/users")
def create_user(
    request: Request,
    username: str = Form(...),
    full_name: str = Form(...),
    email: str = Form(...),
    role: str = Form(...),
    password: str = Form(...),
    session: Session = Depends(get_session),
    admin: User = Depends(require_admin),
) -> RedirectResponse:
    username = username.strip().lower()
    email = email.strip().lower()

    if role not in {r.value for r in Role}:
        return RedirectResponse(
            "/admin/users?error=Unknown+role", status_code=status.HTTP_303_SEE_OTHER
        )
    if len(password) < MIN_PASSWORD_LENGTH:
        return RedirectResponse(
            f"/admin/users?error=Password+must+be+at+least+{MIN_PASSWORD_LENGTH}+characters",
            status_code=status.HTTP_303_SEE_OTHER,
        )
    if not username.isidentifier():
        return RedirectResponse(
            "/admin/users?error=Username+must+be+letters,+digits+and+underscores",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    existing = session.scalar(
        select(User).where((User.username == username) | (User.email == email))
    )
    if existing is not None:
        return RedirectResponse(
            "/admin/users?error=Username+or+email+already+exists",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    user = User(
        username=username,
        email=email,
        full_name=full_name.strip(),
        password_hash=hash_password(password),
        role=Role(role),
    )
    session.add(user)
    session.flush()

    record_audit(
        session,
        "user_created",
        user=admin,
        entity_type="user",
        entity_id=user.id,
        detail=f"username={username} role={role}",
        request=request,
    )
    session.commit()

    return RedirectResponse(
        f"/admin/users?flash=Created+{username}", status_code=status.HTTP_303_SEE_OTHER
    )


@router.post("/users/{user_id}/role")
def change_role(
    request: Request,
    user_id: int,
    role: str = Form(...),
    session: Session = Depends(get_session),
    admin: User = Depends(require_admin),
) -> RedirectResponse:
    target = session.get(User, user_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found.")
    if role not in {r.value for r in Role}:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Unknown role.")

    new_role = Role(role)
    if new_role is target.role:
        return RedirectResponse("/admin/users", status_code=status.HTTP_303_SEE_OTHER)

    # Self-demotion is the classic way to lock yourself out of your own panel.
    if target.id == admin.id:
        return RedirectResponse(
            "/admin/users?error=You+cannot+change+your+own+role",
            status_code=status.HTTP_303_SEE_OTHER,
        )
    if (
        target.role is Role.ADMIN
        and new_role is not Role.ADMIN
        and _active_admin_count(session, exclude_id=target.id) == 0
    ):
        return RedirectResponse(
            "/admin/users?error=Cannot+demote+the+last+active+administrator",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    previous = target.role
    target.role = new_role
    record_audit(
        session,
        "user_role_changed",
        user=admin,
        entity_type="user",
        entity_id=target.id,
        detail=f"{target.username}: {previous.value} -> {new_role.value}",
        request=request,
    )
    session.commit()

    return RedirectResponse(
        f"/admin/users?flash={target.username}+is+now+{new_role.label}".replace(" ", "+"),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/users/{user_id}/toggle")
def toggle_active(
    request: Request,
    user_id: int,
    session: Session = Depends(get_session),
    admin: User = Depends(require_admin),
) -> RedirectResponse:
    target = session.get(User, user_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found.")

    if target.id == admin.id:
        return RedirectResponse(
            "/admin/users?error=You+cannot+deactivate+your+own+account",
            status_code=status.HTTP_303_SEE_OTHER,
        )
    if (
        target.is_active
        and target.role is Role.ADMIN
        and _active_admin_count(session, exclude_id=target.id) == 0
    ):
        return RedirectResponse(
            "/admin/users?error=Cannot+deactivate+the+last+active+administrator",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    target.is_active = not target.is_active
    if target.is_active:
        # Reactivating clears the brute-force lockout counter.
        target.failed_login_count = 0

    record_audit(
        session,
        "user_activated" if target.is_active else "user_deactivated",
        user=admin,
        entity_type="user",
        entity_id=target.id,
        detail=target.username,
        request=request,
    )
    session.commit()

    state = "activated" if target.is_active else "deactivated"
    return RedirectResponse(
        f"/admin/users?flash={target.username}+{state}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/users/{user_id}/reset-password")
def reset_password(
    request: Request,
    user_id: int,
    session: Session = Depends(get_session),
    admin: User = Depends(require_admin),
) -> RedirectResponse:
    """Issue a new random password.

    Shown once in the flash message and never stored in plaintext, so an admin
    can read it out to the user but it cannot be recovered from the database.
    """
    target = session.get(User, user_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found.")

    new_password = secrets.token_urlsafe(12)
    target.password_hash = hash_password(new_password)
    target.failed_login_count = 0

    record_audit(
        session,
        "user_password_reset",
        user=admin,
        entity_type="user",
        entity_id=target.id,
        detail=target.username,  # never the password itself
        request=request,
    )
    session.commit()

    return RedirectResponse(
        f"/admin/users?flash=New+password+for+{target.username}:+{new_password}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.get("/audit", response_class=HTMLResponse)
def audit_log(
    request: Request,
    page: int = 1,
    action: str = "",
    session: Session = Depends(get_session),
    admin: User = Depends(require_admin),
) -> HTMLResponse:
    page_size = 50
    page = max(page, 1)

    query = select(AuditLog).order_by(AuditLog.timestamp.desc())
    if action:
        query = query.where(AuditLog.action == action)

    rows: List[AuditLog] = list(
        session.scalars(query.limit(page_size + 1).offset((page - 1) * page_size))
    )
    has_next = len(rows) > page_size

    actions = [
        value
        for (value,) in session.execute(
            select(AuditLog.action).distinct().order_by(AuditLog.action)
        ).all()
    ]

    return templates.TemplateResponse(
        request,
        "admin/audit.html",
        {
            "user": admin,
            "entries": rows[:page_size],
            "page": page,
            "has_next": has_next,
            "actions": actions,
            "selected_action": action,
        },
    )


@router.get("/system", response_class=HTMLResponse)
def system_overview(
    request: Request,
    session: Session = Depends(get_session),
    admin: User = Depends(require_admin),
) -> HTMLResponse:
    """Model, storage and configuration state — the administrator's health view."""
    from web.config import settings

    def _directory_size(path) -> tuple:
        """Return (file count, megabytes) for a directory, tolerating absence."""
        try:
            files = [p for p in path.rglob("*") if p.is_file()]
        except OSError:
            return 0, 0.0
        return len(files), sum(p.stat().st_size for p in files) / 1e6

    from datetime import timedelta

    from web.models import utcnow

    now = utcnow()

    # Daily activity for the last 14 days: inspections created, sign-ins, and
    # failed sign-ins. This is the system's own vital signs — deliberately not the
    # quality metrics a QA manager reads, which live under /reports.
    activity_days = []
    for offset in range(13, -1, -1):
        day_start = (now - timedelta(days=offset)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        day_end = day_start + timedelta(days=1)
        activity_days.append(
            {
                "day": day_start.strftime("%d %b"),
                "inspections": session.scalar(
                    select(func.count(Inspection.id)).where(
                        Inspection.created_at >= day_start,
                        Inspection.created_at < day_end,
                    )
                )
                or 0,
                "logins": session.scalar(
                    select(func.count(AuditLog.id)).where(
                        AuditLog.action == "login",
                        AuditLog.timestamp >= day_start,
                        AuditLog.timestamp < day_end,
                    )
                )
                or 0,
                "failures": session.scalar(
                    select(func.count(AuditLog.id)).where(
                        AuditLog.action == "login_failed",
                        AuditLog.timestamp >= day_start,
                        AuditLog.timestamp < day_end,
                    )
                )
                or 0,
            }
        )

    # Which actions dominate the audit log — a usage profile of the platform.
    action_counts = [
        {"action": action, "count": count}
        for action, count in session.execute(
            select(AuditLog.action, func.count(AuditLog.id))
            .group_by(AuditLog.action)
            .order_by(func.count(AuditLog.id).desc())
            .limit(10)
        ).all()
    ]

    upload_count, upload_mb = _directory_size(settings.upload_dir)
    annotated_count, annotated_mb = _directory_size(settings.annotated_dir)

    inspections = session.scalar(select(func.count(Inspection.id))) or 0
    reviewed = (
        session.scalar(
            select(func.count(Inspection.id)).where(
                Inspection.review_verdict.isnot(None)
            )
        )
        or 0
    )
    avg_latency = session.scalar(select(func.avg(Inspection.latency_ms)))

    return templates.TemplateResponse(
        request,
        "admin/system.html",
        {
            "user": admin,
            "models": models_available(),
            "pipeline": pipeline_summary(),
            "storage": {
                "uploads": upload_count,
                "uploads_mb": upload_mb,
                "annotated": annotated_count,
                "annotated_mb": annotated_mb,
            },
            "stats": {
                "inspections": inspections,
                "reviewed": reviewed,
                "unreviewed": inspections - reviewed,
                "avg_latency": avg_latency,
            },
            "environment": settings.environment,
            "is_production": settings.is_production,
            "activity_days": activity_days,
            "action_counts": action_counts,
        },
    )
