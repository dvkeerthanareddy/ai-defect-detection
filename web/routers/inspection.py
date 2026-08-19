"""Inspection module: run inspections, browse history, review verdicts.

Access rules enforced here:

* any signed-in user may run an inspection;
* Operators see only their own inspections, QA Managers and Admins see all;
* only QA Managers and Admins may confirm or overturn a verdict.

The review step is the reason the roles exist. The model's verdict is never
mutated — a human decision is written to separate columns, so an overturned call
remains visible and the disagreement rate is measurable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from web.config import settings
from web.database import get_session
from web.models import Batch, Inspection, Role, User, Verdict, utcnow
from web.security import record_audit, require_reviewer, require_user
from web.services.inference import (
    ImageRejected,
    models_available,
    pipeline_summary,
    run_inspection,
)
from web.templating import templates

router = APIRouter(prefix="/inspection", tags=["inspection"])

PAGE_SIZE = 20


def _visible_inspections(user: User):
    """Base query honouring the caller's visibility scope."""
    query = select(Inspection).order_by(Inspection.created_at.desc())
    if not user.can_view_all_inspections():
        query = query.where(Inspection.created_by_id == user.id)
    return query


def _load_or_404(session: Session, inspection_id: int, user: User) -> Inspection:
    inspection = session.get(Inspection, inspection_id)
    if inspection is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found.")
    # An Operator must not be able to read a colleague's inspection by guessing
    # an id, so ownership is re-checked on the object itself.
    if (
        not user.can_view_all_inspections()
        and inspection.created_by_id != user.id
    ):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Operators may only view their own inspections.",
        )
    return inspection


# ---------------------------------------------------------------------------
# Run a new inspection
# ---------------------------------------------------------------------------


@router.get("/new", response_class=HTMLResponse)
def new_inspection_form(
    request: Request, user: User = Depends(require_user)
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "inspection/new.html",
        {
            "user": user,
            "models": models_available(),
            "max_batch": settings.max_batch_files,
        },
    )


@router.post("/new", response_class=HTMLResponse)
async def create_inspection(
    request: Request,
    files: List[UploadFile] = File(...),
    batch_reference: str = Form(""),
    notes: str = Form(""),
    confidence: float = Form(0.25),
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
) -> HTMLResponse:
    """Inspect one or many uploaded surfaces.

    A single file goes straight to its result page; several are grouped into a
    batch so the operator gets one summary instead of N pages.
    """
    models = models_available()
    if not models["classifier"] and not models["detector"]:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "No trained models are installed. Train them before inspecting.",
        )

    uploads = [f for f in files if f.filename]
    if not uploads:
        return templates.TemplateResponse(
            request,
            "inspection/new.html",
            {
                "user": user,
                "models": models,
                "error": "Select at least one image to inspect.",
                "max_batch": settings.max_batch_files,
            },
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    if len(uploads) > settings.max_batch_files:
        return templates.TemplateResponse(
            request,
            "inspection/new.html",
            {
                "user": user,
                "models": models,
                "error": (
                    f"{len(uploads)} files exceeds the "
                    f"{settings.max_batch_files}-image batch limit."
                ),
                "max_batch": settings.max_batch_files,
            },
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    confidence = min(max(confidence, 0.05), 0.95)

    batch: Optional[Batch] = None
    if len(uploads) > 1:
        batch = Batch(
            reference=batch_reference.strip() or f"BATCH-{utcnow():%Y%m%d-%H%M%S}",
            notes=notes.strip() or None,
            created_by_id=user.id,
        )
        session.add(batch)
        session.flush()  # assign batch.id before the inspections reference it

    created: List[Inspection] = []
    rejected: List[str] = []

    for upload in uploads:
        payload = await upload.read()
        try:
            result, stored, annotated, latency_ms = run_inspection(
                upload.filename, payload, conf_threshold=confidence
            )
        except ImageRejected as exc:
            # One bad file must not discard the whole batch.
            rejected.append(str(exc))
            continue

        inspection = Inspection(
            original_filename=upload.filename[:255],
            stored_filename=stored,
            annotated_filename=annotated,
            verdict=Verdict(result.verdict),
            predicted_class=result.predicted_class,
            confidence=result.confidence,
            confidence_band=result.confidence_band,
            decision_reason=result.decision_reason,
            severity=result.severity,
            defect_area_fraction=result.defect_area_fraction,
            detection_count=len(result.detections),
            detections_json=json.dumps([d.__dict__ for d in result.detections]),
            probabilities_json=json.dumps(result.class_probabilities),
            present_defects_json=json.dumps(result.present_defects),
            latency_ms=latency_ms,
            created_by_id=user.id,
            batch_id=batch.id if batch else None,
        )
        session.add(inspection)
        created.append(inspection)

    if not created:
        session.rollback()
        return templates.TemplateResponse(
            request,
            "inspection/new.html",
            {
                "user": user,
                "models": models,
                "error": "No file could be inspected.",
                "rejected": rejected,
                "max_batch": settings.max_batch_files,
            },
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    session.flush()
    record_audit(
        session,
        "inspection_created",
        user=user,
        entity_type="batch" if batch else "inspection",
        entity_id=batch.id if batch else created[0].id,
        detail=(
            f"{len(created)} surface(s) inspected"
            + (f", {len(rejected)} rejected" if rejected else "")
        ),
        request=request,
    )
    session.commit()

    if batch is not None:
        return RedirectResponse(
            f"/inspection/batch/{batch.id}", status_code=status.HTTP_303_SEE_OTHER
        )
    return RedirectResponse(
        f"/inspection/{created[0].id}", status_code=status.HTTP_303_SEE_OTHER
    )


# ---------------------------------------------------------------------------
# History and detail
# ---------------------------------------------------------------------------


@router.get("", response_class=HTMLResponse)
def inspection_history(
    request: Request,
    page: int = 1,
    verdict: str = "",
    defect: str = "",
    pending: str = "",
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
) -> HTMLResponse:
    query = _visible_inspections(user)

    if verdict in {v.value for v in Verdict}:
        query = query.where(Inspection.verdict == Verdict(verdict))
    if defect:
        query = query.where(Inspection.predicted_class == defect)
    if pending == "1":
        query = query.where(Inspection.review_verdict.is_(None)).where(
            Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL])
        )

    page = max(page, 1)
    rows = list(
        session.scalars(query.limit(PAGE_SIZE + 1).offset((page - 1) * PAGE_SIZE))
    )
    has_next = len(rows) > PAGE_SIZE

    return templates.TemplateResponse(
        request,
        "inspection/history.html",
        {
            "user": user,
            "inspections": rows[:PAGE_SIZE],
            "page": page,
            "has_next": has_next,
            "filters": {"verdict": verdict, "defect": defect, "pending": pending},
            "defect_classes": _defect_classes(),
        },
    )


def _defect_classes() -> List[str]:
    from src.config import load_config

    return load_config().classes


@router.get("/{inspection_id}", response_class=HTMLResponse)
def inspection_detail(
    request: Request,
    inspection_id: int,
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
) -> HTMLResponse:
    inspection = _load_or_404(session, inspection_id, user)
    return templates.TemplateResponse(
        request,
        "inspection/detail.html",
        {"user": user, "inspection": inspection, "pipeline": pipeline_summary()},
    )


@router.get("/batch/{batch_id}", response_class=HTMLResponse)
def batch_detail(
    request: Request,
    batch_id: int,
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
) -> HTMLResponse:
    batch = session.get(Batch, batch_id)
    if batch is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Batch not found.")
    if not user.can_view_all_inspections() and batch.created_by_id != user.id:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, "Operators may only view their own batches."
        )

    inspections = batch.inspections
    summary = {
        "total": len(inspections),
        "fail": sum(1 for i in inspections if i.final_verdict is Verdict.FAIL),
        "review": sum(1 for i in inspections if i.final_verdict is Verdict.REVIEW),
        "pass": sum(1 for i in inspections if i.final_verdict is Verdict.PASS),
    }
    distribution: dict = {}
    for item in inspections:
        if item.predicted_class:
            distribution[item.predicted_class] = (
                distribution.get(item.predicted_class, 0) + 1
            )

    return templates.TemplateResponse(
        request,
        "inspection/batch.html",
        {
            "user": user,
            "batch": batch,
            "inspections": inspections,
            "summary": summary,
            "distribution": dict(
                sorted(distribution.items(), key=lambda kv: -kv[1])
            ),
        },
    )


# ---------------------------------------------------------------------------
# Image serving — authenticated, never a bare static mount
# ---------------------------------------------------------------------------


@router.get("/{inspection_id}/image")
def inspection_image(
    inspection_id: int,
    annotated: bool = False,
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
) -> FileResponse:
    """Serve an inspection image through the same permission check as its page.

    Uploads deliberately do **not** live under the /static mount: that would make
    every surface image world-readable to anyone who guessed a filename.
    """
    inspection = _load_or_404(session, inspection_id, user)

    if annotated and inspection.annotated_filename:
        path = settings.annotated_dir / inspection.annotated_filename
    else:
        path = settings.upload_dir / inspection.stored_filename

    # Defence in depth: the filenames are app-generated UUIDs, but confirm the
    # resolved path really sits inside the intended directory before serving it.
    resolved = path.resolve()
    allowed_roots = (settings.upload_dir.resolve(), settings.annotated_dir.resolve())
    if not any(root in resolved.parents for root in allowed_roots):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found.")
    if not resolved.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image file is missing.")

    return FileResponse(resolved)


# ---------------------------------------------------------------------------
# Review workflow — QA Manager / Admin only
# ---------------------------------------------------------------------------


@router.post("/{inspection_id}/review")
def submit_review(
    request: Request,
    inspection_id: int,
    decision: str = Form(...),
    notes: str = Form(""),
    session: Session = Depends(get_session),
    reviewer: User = Depends(require_reviewer),
) -> RedirectResponse:
    """Confirm or overturn a model verdict.

    The model's original verdict column is left untouched; the human decision is
    recorded alongside it. That preserves the disagreement signal, which the
    reports use to show how often the model is overruled.
    """
    inspection = session.get(Inspection, inspection_id)
    if inspection is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found.")

    if decision not in {v.value for v in Verdict}:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Unknown review decision.")

    new_verdict = Verdict(decision)
    overturned = new_verdict != inspection.verdict

    inspection.review_verdict = new_verdict
    inspection.review_notes = notes.strip() or None
    inspection.reviewed_by_id = reviewer.id
    inspection.reviewed_at = utcnow()

    record_audit(
        session,
        "verdict_overturned" if overturned else "verdict_confirmed",
        user=reviewer,
        entity_type="inspection",
        entity_id=inspection.id,
        detail=(
            f"model={inspection.verdict.value} human={new_verdict.value}"
            + (f" notes={notes.strip()[:200]}" if notes.strip() else "")
        ),
        request=request,
    )
    session.commit()

    return RedirectResponse(
        f"/inspection/{inspection.id}", status_code=status.HTTP_303_SEE_OTHER
    )
