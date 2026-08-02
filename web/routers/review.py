"""QA review queue — the QA Manager's primary workspace.

Separate from the general inspection history because it is a different job: the
queue is a worklist ordered oldest-first (so nothing is starved), filtered to what
still needs a decision, and it offers bulk confirmation for the routine cases so a
reviewer's attention goes to the ambiguous ones.
"""

from __future__ import annotations

from datetime import timedelta
from typing import List

from fastapi import APIRouter, Depends, Form, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from web.database import get_session
from web.models import Inspection, User, Verdict, utcnow
from web.security import record_audit, require_reviewer
from web.templating import templates

router = APIRouter(prefix="/review", tags=["review"])

PAGE_SIZE = 15


def _queue_query(band: str = "", defect: str = ""):
    """Unreviewed surfaces that need a decision, oldest first."""
    query = (
        select(Inspection)
        .where(Inspection.review_verdict.is_(None))
        .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
        .order_by(Inspection.created_at.asc())
    )
    if band in {"high", "medium", "low"}:
        query = query.where(Inspection.confidence_band == band)
    if defect:
        query = query.where(Inspection.predicted_class == defect)
    return query


@router.get("", response_class=HTMLResponse)
def review_queue(
    request: Request,
    page: int = 1,
    band: str = "",
    defect: str = "",
    session: Session = Depends(get_session),
    reviewer: User = Depends(require_reviewer),
) -> HTMLResponse:
    page = max(page, 1)
    rows: List[Inspection] = list(
        session.scalars(
            _queue_query(band, defect)
            .limit(PAGE_SIZE + 1)
            .offset((page - 1) * PAGE_SIZE)
        )
    )
    has_next = len(rows) > PAGE_SIZE
    queue = rows[:PAGE_SIZE]

    total_pending = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(Inspection.review_verdict.is_(None))
            .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
        )
        or 0
    )

    # Split the queue by why it is here: uncertain calls need judgement, while
    # high-confidence detections are usually a formality.
    uncertain = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(Inspection.review_verdict.is_(None))
            .where(Inspection.verdict == Verdict.REVIEW)
        )
        or 0
    )

    oldest = session.scalar(
        select(func.min(Inspection.created_at)).where(
            Inspection.review_verdict.is_(None),
            Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]),
        )
    )
    waiting_hours = None
    if oldest is not None:
        reference = oldest if oldest.tzinfo else oldest.replace(tzinfo=utcnow().tzinfo)
        waiting_hours = (utcnow() - reference).total_seconds() / 3600

    reviewed_today = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(Inspection.reviewed_by_id == reviewer.id)
            .where(Inspection.reviewed_at >= utcnow() - timedelta(hours=24))
        )
        or 0
    )

    from src.config import load_config

    return templates.TemplateResponse(
        request,
        "review/queue.html",
        {
            "user": reviewer,
            "queue": queue,
            "page": page,
            "has_next": has_next,
            "filters": {"band": band, "defect": defect},
            "defect_classes": load_config().classes,
            "summary": {
                "pending": total_pending,
                "uncertain": uncertain,
                "confirmable": total_pending - uncertain,
                "waiting_hours": waiting_hours,
                "reviewed_today": reviewed_today,
            },
        },
    )


@router.post("/bulk")
def bulk_confirm(
    request: Request,
    inspection_ids: List[int] = Form(default=[]),
    session: Session = Depends(get_session),
    reviewer: User = Depends(require_reviewer),
) -> RedirectResponse:
    """Confirm several model verdicts at once.

    Deliberately confirm-only: bulk *overturning* would let a reviewer change many
    verdicts without looking at any of them, which is exactly the rubber-stamping
    the review step exists to prevent. Overturning stays one-at-a-time, on the
    detail page, with the image in view.
    """
    if not inspection_ids:
        return RedirectResponse("/review", status_code=status.HTTP_303_SEE_OTHER)

    rows = list(
        session.scalars(
            select(Inspection)
            .where(Inspection.id.in_(inspection_ids))
            .where(Inspection.review_verdict.is_(None))
        )
    )

    for inspection in rows:
        inspection.review_verdict = inspection.verdict  # confirming, not changing
        inspection.reviewed_by_id = reviewer.id
        inspection.reviewed_at = utcnow()
        inspection.review_notes = "Confirmed in bulk from the review queue."

    record_audit(
        session,
        "verdict_confirmed_bulk",
        user=reviewer,
        entity_type="inspection",
        detail=f"{len(rows)} verdict(s) confirmed: "
        + ",".join(str(r.id) for r in rows[:25]),
        request=request,
    )
    session.commit()

    return RedirectResponse(
        f"/review?flash={len(rows)}+confirmed", status_code=status.HTTP_303_SEE_OTHER
    )
