"""Role-aware dashboard.

Operators see their own throughput; QA Managers and Admins see the plant view
plus the review queue. The template is shared — the data handed to it differs by
role, which keeps one layout instead of three near-identical ones.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Dict, List

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from web.database import get_session
from web.models import Inspection, User, Verdict, utcnow
from web.security import require_user
from web.services.inference import models_available
from web.templating import templates

router = APIRouter(tags=["dashboard"])


def _scope(query, user: User):
    """Restrict a query to the caller's own rows unless they may see everything."""
    if not user.can_view_all_inspections():
        return query.where(Inspection.created_by_id == user.id)
    return query


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard(
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
) -> HTMLResponse:
    now = utcnow()
    day_ago = now - timedelta(hours=24)
    week_ago = now - timedelta(days=7)

    total = session.scalar(_scope(select(func.count(Inspection.id)), user)) or 0
    last_24h = (
        session.scalar(
            _scope(
                select(func.count(Inspection.id)).where(Inspection.created_at >= day_ago),
                user,
            )
        )
        or 0
    )

    # Verdict mix over the last week, counted on the *final* verdict so a
    # reviewer's correction is reflected rather than the raw model output.
    verdict_counts: Dict[str, int] = {v.value: 0 for v in Verdict}
    rows = session.execute(
        _scope(
            select(
                func.coalesce(Inspection.review_verdict, Inspection.verdict),
                func.count(Inspection.id),
            ).where(Inspection.created_at >= week_ago),
            user,
        ).group_by(func.coalesce(Inspection.review_verdict, Inspection.verdict))
    ).all()
    for verdict, count in rows:
        key = verdict.value if hasattr(verdict, "value") else str(verdict)
        verdict_counts[key] = count

    week_total = sum(verdict_counts.values())
    fail_rate = verdict_counts["FAIL"] / week_total if week_total else 0.0

    # Defect distribution this week.
    distribution = {
        name: count
        for name, count in session.execute(
            _scope(
                select(Inspection.predicted_class, func.count(Inspection.id))
                .where(Inspection.created_at >= week_ago)
                .where(Inspection.predicted_class.isnot(None)),
                user,
            )
            .group_by(Inspection.predicted_class)
            .order_by(func.count(Inspection.id).desc())
        ).all()
    }

    pending_query = (
        select(func.count(Inspection.id))
        .where(Inspection.review_verdict.is_(None))
        .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
    )
    pending_review = session.scalar(_scope(pending_query, user)) or 0

    recent: List[Inspection] = list(
        session.scalars(
            _scope(select(Inspection), user)
            .order_by(Inspection.created_at.desc())
            .limit(8)
        )
    )

    review_queue: List[Inspection] = []
    if user.can_review():
        review_queue = list(
            session.scalars(
                select(Inspection)
                .where(Inspection.review_verdict.is_(None))
                .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
                .order_by(Inspection.created_at.asc())
                .limit(8)
            )
        )

    average_latency = session.scalar(
        _scope(select(func.avg(Inspection.latency_ms)), user)
    )

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "user": user,
            "models": models_available(),
            "metrics": {
                "total": total,
                "last_24h": last_24h,
                "fail_rate": fail_rate,
                "pending_review": pending_review,
                "average_latency": average_latency,
                "week_total": week_total,
            },
            "verdict_counts": verdict_counts,
            "distribution": distribution,
            "recent": recent,
            "review_queue": review_queue,
        },
    )
