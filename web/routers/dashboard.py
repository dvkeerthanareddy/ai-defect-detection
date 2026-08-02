"""Role-specific dashboards.

Each role gets its own template and its own query set, because each role has a
different question on arriving:

* **Operator** — "what have I inspected, and did anything fail?"
* **QA Manager** — "what is waiting for me, and is the plant trending badly?"
* **Admin** — "is the system healthy and who is using it?"

A shared dashboard with sections hidden per role would mean every role paying the
query cost of every other role's panels, and would read as one screen with pieces
missing rather than three purpose-built views.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Dict, List

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from web.database import get_session
from web.models import AuditLog, Batch, Inspection, Role, User, Verdict, utcnow
from web.security import require_user
from web.services.inference import models_available
from web.templating import templates

router = APIRouter(tags=["dashboard"])


def _final_verdict_column():
    """A human decision supersedes the model's, so count on the final value."""
    return func.coalesce(Inspection.review_verdict, Inspection.verdict)


def _verdict_counts(session: Session, *filters) -> Dict[str, int]:
    counts = {v.value: 0 for v in Verdict}
    rows = session.execute(
        select(_final_verdict_column(), func.count(Inspection.id))
        .where(*filters)
        .group_by(_final_verdict_column())
    ).all()
    for verdict, count in rows:
        key = verdict.value if hasattr(verdict, "value") else str(verdict)
        counts[key] = count
    return counts


def _distribution(session: Session, *filters) -> Dict[str, int]:
    return {
        name: count
        for name, count in session.execute(
            select(Inspection.predicted_class, func.count(Inspection.id))
            .where(*filters)
            .where(Inspection.predicted_class.isnot(None))
            .group_by(Inspection.predicted_class)
            .order_by(func.count(Inspection.id).desc())
        ).all()
    }


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------


def _operator_context(session: Session, user: User) -> dict:
    now = utcnow()
    mine = (Inspection.created_by_id == user.id,)
    day = (*mine, Inspection.created_at >= now - timedelta(hours=24))
    week = (*mine, Inspection.created_at >= now - timedelta(days=7))

    total = session.scalar(select(func.count(Inspection.id)).where(*mine)) or 0
    today = session.scalar(select(func.count(Inspection.id)).where(*day)) or 0
    verdicts = _verdict_counts(session, *week)
    week_total = sum(verdicts.values())

    recent = list(
        session.scalars(
            select(Inspection)
            .where(*mine)
            .order_by(Inspection.created_at.desc())
            .limit(10)
        )
    )
    awaiting = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(*mine)
            .where(Inspection.review_verdict.is_(None))
            .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
        )
        or 0
    )
    batches = list(
        session.scalars(
            select(Batch)
            .where(Batch.created_by_id == user.id)
            .order_by(Batch.created_at.desc())
            .limit(4)
        )
    )

    return {
        "metrics": {
            "total": total,
            "today": today,
            "week_total": week_total,
            "fail_rate": (verdicts["FAIL"] / week_total) if week_total else 0.0,
            "awaiting": awaiting,
        },
        "verdicts": verdicts,
        "distribution": _distribution(session, *week),
        "recent": recent,
        "batches": batches,
    }


# ---------------------------------------------------------------------------
# QA Manager
# ---------------------------------------------------------------------------


def _qa_context(session: Session, user: User) -> dict:
    now = utcnow()
    week = (Inspection.created_at >= now - timedelta(days=7),)

    total = session.scalar(select(func.count(Inspection.id))) or 0
    verdicts = _verdict_counts(session, *week)
    week_total = sum(verdicts.values())

    pending = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(Inspection.review_verdict.is_(None))
            .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
        )
        or 0
    )
    reviewed = (
        session.scalar(
            select(func.count(Inspection.id)).where(
                Inspection.review_verdict.isnot(None)
            )
        )
        or 0
    )
    overturned = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(Inspection.review_verdict.isnot(None))
            .where(Inspection.review_verdict != Inspection.verdict)
        )
        or 0
    )

    queue = list(
        session.scalars(
            select(Inspection)
            .where(Inspection.review_verdict.is_(None))
            .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
            .order_by(Inspection.created_at.asc())
            .limit(8)
        )
    )

    # Throughput per operator this week, so a manager can see who is inspecting.
    operators = [
        {"name": full_name, "username": username, "count": count}
        for full_name, username, count in session.execute(
            select(User.full_name, User.username, func.count(Inspection.id))
            .join(Inspection, Inspection.created_by_id == User.id)
            .where(*week)
            .group_by(User.id)
            .order_by(func.count(Inspection.id).desc())
            .limit(6)
        ).all()
    ]

    return {
        "metrics": {
            "total": total,
            "week_total": week_total,
            "fail_rate": (verdicts["FAIL"] / week_total) if week_total else 0.0,
            "pending": pending,
            "agreement": ((reviewed - overturned) / reviewed) if reviewed else None,
            "reviewed": reviewed,
            "overturned": overturned,
        },
        "verdicts": verdicts,
        "distribution": _distribution(session, *week),
        "queue": queue,
        "operators": operators,
    }


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------


def _admin_context(session: Session, user: User) -> dict:
    now = utcnow()

    users_total = session.scalar(select(func.count(User.id))) or 0
    users_active = (
        session.scalar(select(func.count(User.id)).where(User.is_active.is_(True))) or 0
    )
    by_role = {
        (role.value if hasattr(role, "value") else str(role)): count
        for role, count in session.execute(
            select(User.role, func.count(User.id)).group_by(User.role)
        ).all()
    }

    inspections_total = session.scalar(select(func.count(Inspection.id))) or 0
    audit_total = session.scalar(select(func.count(AuditLog.id))) or 0
    failed_logins = (
        session.scalar(
            select(func.count(AuditLog.id))
            .where(AuditLog.action == "login_failed")
            .where(AuditLog.timestamp >= now - timedelta(hours=24))
        )
        or 0
    )
    locked = (
        session.scalar(select(func.count(User.id)).where(User.failed_login_count >= 10))
        or 0
    )

    recent_activity = list(
        session.scalars(
            select(AuditLog).order_by(AuditLog.timestamp.desc()).limit(12)
        )
    )
    recent_signins = list(
        session.scalars(
            select(User)
            .where(User.last_login_at.isnot(None))
            .order_by(User.last_login_at.desc())
            .limit(6)
        )
    )

    return {
        "metrics": {
            "users_total": users_total,
            "users_active": users_active,
            "inspections_total": inspections_total,
            "audit_total": audit_total,
            "failed_logins": failed_logins,
            "locked": locked,
        },
        "by_role": by_role,
        "activity": recent_activity,
        "signins": recent_signins,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

TEMPLATES = {
    Role.OPERATOR: ("dashboard/operator.html", _operator_context),
    Role.QA_MANAGER: ("dashboard/qa.html", _qa_context),
    Role.ADMIN: ("dashboard/admin.html", _admin_context),
}


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard(
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
) -> HTMLResponse:
    template, builder = TEMPLATES[user.role]
    context = builder(session, user)
    context.update({"user": user, "models": models_available()})
    return templates.TemplateResponse(request, template, context)


@router.get("/api/metrics")
def live_metrics(
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
) -> JSONResponse:
    """Numbers only, for the dashboard's live refresh.

    The page polls this instead of reloading, so an operator watching a line does
    not lose scroll position every few seconds. Scoped by role exactly like the
    dashboard itself — this endpoint is not a way around the visibility rules.
    """
    now = utcnow()

    if user.role is Role.OPERATOR:
        mine = (Inspection.created_by_id == user.id,)
        week = (*mine, Inspection.created_at >= now - timedelta(days=7))
        verdicts = _verdict_counts(session, *week)
        week_total = sum(verdicts.values())
        payload = {
            "total": session.scalar(select(func.count(Inspection.id)).where(*mine)) or 0,
            "today": session.scalar(
                select(func.count(Inspection.id)).where(
                    *mine, Inspection.created_at >= now - timedelta(hours=24)
                )
            )
            or 0,
            "fail_rate": (verdicts["FAIL"] / week_total) if week_total else 0.0,
            "awaiting": session.scalar(
                select(func.count(Inspection.id))
                .where(*mine)
                .where(Inspection.review_verdict.is_(None))
                .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
            )
            or 0,
            "verdicts": verdicts,
        }

    elif user.role is Role.QA_MANAGER:
        week = (Inspection.created_at >= now - timedelta(days=7),)
        verdicts = _verdict_counts(session, *week)
        week_total = sum(verdicts.values())
        payload = {
            "total": session.scalar(select(func.count(Inspection.id))) or 0,
            "pending": session.scalar(
                select(func.count(Inspection.id))
                .where(Inspection.review_verdict.is_(None))
                .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
            )
            or 0,
            "fail_rate": (verdicts["FAIL"] / week_total) if week_total else 0.0,
            "verdicts": verdicts,
        }

    else:
        payload = {
            "users_active": session.scalar(
                select(func.count(User.id)).where(User.is_active.is_(True))
            )
            or 0,
            "inspections_total": session.scalar(select(func.count(Inspection.id))) or 0,
            "failed_logins": session.scalar(
                select(func.count(AuditLog.id))
                .where(AuditLog.action == "login_failed")
                .where(AuditLog.timestamp >= now - timedelta(hours=24))
            )
            or 0,
            "audit_total": session.scalar(select(func.count(AuditLog.id))) or 0,
        }

    payload["server_time"] = now.strftime("%H:%M:%S")
    return JSONResponse(payload)
