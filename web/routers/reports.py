"""Reports and analytics — QA Manager and Admin only.

Includes the metric that matters most for trusting an automated inspection line:
**reviewer agreement**, i.e. how often a human overturns the model. A rising
disagreement rate is the earliest signal that the model has drifted away from the
surfaces the line is actually producing.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from web.database import get_session
from web.models import Inspection, User, Verdict, utcnow
from web.security import record_audit, require_reviewer
from web.templating import templates

router = APIRouter(prefix="/reports", tags=["reports"])


def _parse_date(value: Optional[str], default: datetime) -> datetime:
    if not value:
        return default
    try:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return default


@router.get("", response_class=HTMLResponse)
def reports_home(
    request: Request,
    start: Optional[str] = None,
    end: Optional[str] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require_reviewer),
) -> HTMLResponse:
    now = utcnow()
    start_dt = _parse_date(start, now - timedelta(days=30))
    # Inclusive end date: shift to the end of the chosen day.
    end_dt = _parse_date(end, now) + timedelta(days=1)

    window = (Inspection.created_at >= start_dt, Inspection.created_at < end_dt)

    total = session.scalar(select(func.count(Inspection.id)).where(*window)) or 0

    verdict_counts: Dict[str, int] = {v.value: 0 for v in Verdict}
    for verdict, count in session.execute(
        select(
            func.coalesce(Inspection.review_verdict, Inspection.verdict),
            func.count(Inspection.id),
        )
        .where(*window)
        .group_by(func.coalesce(Inspection.review_verdict, Inspection.verdict))
    ).all():
        key = verdict.value if hasattr(verdict, "value") else str(verdict)
        verdict_counts[key] = count

    distribution = {
        name: count
        for name, count in session.execute(
            select(Inspection.predicted_class, func.count(Inspection.id))
            .where(*window)
            .where(Inspection.predicted_class.isnot(None))
            .group_by(Inspection.predicted_class)
            .order_by(func.count(Inspection.id).desc())
        ).all()
    }

    severity_mix = {
        name: count
        for name, count in session.execute(
            select(Inspection.severity, func.count(Inspection.id))
            .where(*window)
            .group_by(Inspection.severity)
            .order_by(func.count(Inspection.id).desc())
        ).all()
    }

    # ---- reviewer agreement ----------------------------------------------
    reviewed = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(*window)
            .where(Inspection.review_verdict.isnot(None))
        )
        or 0
    )
    overturned = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(*window)
            .where(Inspection.review_verdict.isnot(None))
            .where(Inspection.review_verdict != Inspection.verdict)
        )
        or 0
    )
    agreement = (reviewed - overturned) / reviewed if reviewed else None

    # ---- daily trend ------------------------------------------------------
    daily_rows = session.execute(
        select(
            func.date(Inspection.created_at).label("day"),
            func.count(Inspection.id),
            func.sum(
                case(
                    (
                        func.coalesce(Inspection.review_verdict, Inspection.verdict)
                        == Verdict.FAIL,
                        1,
                    ),
                    else_=0,
                )
            ),
        )
        .where(*window)
        .group_by(func.date(Inspection.created_at))
        .order_by(func.date(Inspection.created_at))
    ).all()
    trend = [
        {"day": str(day), "total": total_count, "fail": int(fail_count or 0)}
        for day, total_count, fail_count in daily_rows
    ]

    # ---- per-operator throughput -----------------------------------------
    operator_rows = session.execute(
        select(
            User.full_name,
            User.username,
            func.count(Inspection.id),
            func.sum(
                case(
                    (
                        func.coalesce(Inspection.review_verdict, Inspection.verdict)
                        == Verdict.FAIL,
                        1,
                    ),
                    else_=0,
                )
            ),
        )
        .join(Inspection, Inspection.created_by_id == User.id)
        .where(*window)
        .group_by(User.id)
        .order_by(func.count(Inspection.id).desc())
    ).all()
    operators = [
        {
            "name": full_name,
            "username": username,
            "count": count,
            "fail": int(fail or 0),
            "fail_rate": (int(fail or 0) / count) if count else 0.0,
        }
        for full_name, username, count, fail in operator_rows
    ]

    mean_confidence = session.scalar(
        select(func.avg(Inspection.confidence)).where(*window)
    )

    return templates.TemplateResponse(
        request,
        "reports/index.html",
        {
            "user": user,
            "start": start_dt.strftime("%Y-%m-%d"),
            "end": (end_dt - timedelta(days=1)).strftime("%Y-%m-%d"),
            "total": total,
            "verdict_counts": verdict_counts,
            "distribution": distribution,
            "severity_mix": severity_mix,
            "review": {
                "reviewed": reviewed,
                "overturned": overturned,
                "agreement": agreement,
                "pending": (verdict_counts["FAIL"] + verdict_counts["REVIEW"]) - reviewed,
            },
            "trend": trend,
            "operators": operators,
            "mean_confidence": mean_confidence,
        },
    )


@router.get("/export.csv")
def export_csv(
    request: Request,
    start: Optional[str] = None,
    end: Optional[str] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require_reviewer),
) -> StreamingResponse:
    """Export the filtered inspections as CSV for downstream quality systems."""
    now = utcnow()
    start_dt = _parse_date(start, now - timedelta(days=30))
    end_dt = _parse_date(end, now) + timedelta(days=1)

    rows = session.scalars(
        select(Inspection)
        .where(Inspection.created_at >= start_dt, Inspection.created_at < end_dt)
        .order_by(Inspection.created_at)
    ).all()

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "id",
            "timestamp_utc",
            "image",
            "operator",
            "model_verdict",
            "final_verdict",
            "overturned",
            "defect_class",
            # All types found, pipe-separated, so a spreadsheet filter can still
            # match one type inside a multi-defect plate. The single defect_class
            # column stays for anyone whose pivot table already keys on it.
            "defect_types",
            "defect_type_count",
            "confidence",
            "severity",
            "defect_regions",
            "area_fraction",
            "latency_ms",
            "reviewed_by",
            "reviewed_at",
            "review_notes",
        ]
    )
    for item in rows:
        writer.writerow(
            [
                item.id,
                item.created_at.isoformat() if item.created_at else "",
                item.original_filename,
                item.created_by.username if item.created_by else "",
                item.verdict.value,
                item.final_verdict.value,
                "yes" if item.was_overturned else "no",
                item.predicted_class or "",
                "|".join(item.present_defects.keys()),
                item.defect_type_count,
                f"{item.confidence:.4f}" if item.confidence is not None else "",
                item.severity,
                item.detection_count,
                f"{item.defect_area_fraction:.4f}",
                f"{item.latency_ms:.1f}" if item.latency_ms is not None else "",
                item.reviewed_by.username if item.reviewed_by else "",
                item.reviewed_at.isoformat() if item.reviewed_at else "",
                (item.review_notes or "").replace("\n", " "),
            ]
        )

    record_audit(
        session,
        "report_exported",
        user=user,
        detail=f"{len(rows)} row(s), {start_dt:%Y-%m-%d} to {end_dt:%Y-%m-%d}",
        request=request,
    )
    session.commit()

    buffer.seek(0)
    filename = f"inspections_{start_dt:%Y%m%d}_{end_dt:%Y%m%d}.csv"
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/print", response_class=HTMLResponse)
def printable_report(
    request: Request,
    start: Optional[str] = None,
    end: Optional[str] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require_reviewer),
) -> HTMLResponse:
    """A print-ready quality report.

    Rendered as HTML with a print stylesheet rather than generated as a PDF: the
    browser's own "Save as PDF" produces a correct, selectable, accessible
    document with no extra dependency, and the same page can simply be printed.
    """
    now = utcnow()
    start_dt = _parse_date(start, now - timedelta(days=30))
    end_dt = _parse_date(end, now) + timedelta(days=1)
    window = (Inspection.created_at >= start_dt, Inspection.created_at < end_dt)

    rows = list(
        session.scalars(
            select(Inspection).where(*window).order_by(Inspection.created_at)
        )
    )

    verdict_counts: Dict[str, int] = {v.value: 0 for v in Verdict}
    distribution: Dict[str, int] = {}
    severity_mix: Dict[str, int] = {}
    reviewed = overturned = 0

    # Counted per defect *type*, not per plate: a plate carrying a weld line and a
    # punching hole is two occurrences of two different upstream causes, and rolling
    # it up under one class is how a recurring fault stays invisible in the numbers.
    # The consequence is that these counts sum to more than len(rows), which the
    # template states rather than leaving the reader to reconcile.
    multi_defect_plates = 0
    co_occurrence: Dict[str, int] = {}

    for item in rows:
        verdict_counts[item.final_verdict.value] += 1
        for name in item.present_defects:
            distribution[name] = distribution.get(name, 0) + 1
        if item.has_multiple_defect_types:
            multi_defect_plates += 1
            # Which types keep turning up together — the pairing is the diagnostic
            # signal, since two defects sharing a cause will co-occur repeatedly.
            names = sorted(item.present_defects)
            for i, first in enumerate(names):
                for second in names[i + 1:]:
                    key = f"{first} + {second}"
                    co_occurrence[key] = co_occurrence.get(key, 0) + 1
        severity_mix[item.severity] = severity_mix.get(item.severity, 0) + 1
        if item.is_reviewed:
            reviewed += 1
            if item.was_overturned:
                overturned += 1

    distribution = dict(
        sorted(distribution.items(), key=lambda kv: kv[1], reverse=True)
    )
    top_pairs = sorted(co_occurrence.items(), key=lambda kv: kv[1], reverse=True)[:6]

    record_audit(
        session,
        "report_generated",
        user=user,
        detail=f"printable, {len(rows)} row(s), {start_dt:%Y-%m-%d} to {end_dt:%Y-%m-%d}",
        request=request,
    )
    session.commit()

    return templates.TemplateResponse(
        request,
        "reports/print.html",
        {
            "user": user,
            "generated_at": now,
            "start": start_dt.strftime("%Y-%m-%d"),
            "end": (end_dt - timedelta(days=1)).strftime("%Y-%m-%d"),
            "rows": rows,
            "total": len(rows),
            "verdict_counts": verdict_counts,
            "distribution": distribution,
            "multi_defect_plates": multi_defect_plates,
            "top_pairs": top_pairs,
            "severity_mix": dict(sorted(severity_mix.items(), key=lambda kv: -kv[1])),
            "review": {
                "reviewed": reviewed,
                "overturned": overturned,
                "agreement": ((reviewed - overturned) / reviewed) if reviewed else None,
            },
        },
    )


@router.get("/export.json")
def export_json(
    request: Request,
    start: Optional[str] = None,
    end: Optional[str] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require_reviewer),
) -> StreamingResponse:
    """Machine-readable export, for a MES or quality database to ingest."""
    now = utcnow()
    start_dt = _parse_date(start, now - timedelta(days=30))
    end_dt = _parse_date(end, now) + timedelta(days=1)

    rows = list(
        session.scalars(
            select(Inspection)
            .where(Inspection.created_at >= start_dt, Inspection.created_at < end_dt)
            .order_by(Inspection.created_at)
        )
    )

    payload = {
        "generated_at": now.isoformat(),
        "generated_by": user.username,
        "period": {"from": start_dt.isoformat(), "to": end_dt.isoformat()},
        "count": len(rows),
        "inspections": [
            {
                "id": item.id,
                "timestamp": item.created_at.isoformat() if item.created_at else None,
                "image": item.original_filename,
                "operator": item.created_by.username if item.created_by else None,
                "batch": item.batch.reference if item.batch else None,
                "model": {
                    "verdict": item.verdict.value,
                    "defect_class": item.predicted_class,
                    "defect_types": item.present_defects,
                    "defect_type_count": item.defect_type_count,
                    "confidence": item.confidence,
                    "confidence_band": item.confidence_band,
                    "regions": item.detection_count,
                    "area_fraction": item.defect_area_fraction,
                    "latency_ms": item.latency_ms,
                    "reason": item.decision_reason,
                },
                "review": {
                    "verdict": item.review_verdict.value if item.review_verdict else None,
                    "overturned": item.was_overturned,
                    "reviewer": item.reviewed_by.username if item.reviewed_by else None,
                    "reviewed_at": (
                        item.reviewed_at.isoformat() if item.reviewed_at else None
                    ),
                    "notes": item.review_notes,
                },
                "final_verdict": item.final_verdict.value,
                "severity": item.severity,
            }
            for item in rows
        ],
    }

    record_audit(
        session,
        "report_exported",
        user=user,
        detail=f"json, {len(rows)} row(s)",
        request=request,
    )
    session.commit()

    filename = f"inspections_{start_dt:%Y%m%d}_{end_dt:%Y%m%d}.json"
    return StreamingResponse(
        iter([json.dumps(payload, indent=2)]),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
