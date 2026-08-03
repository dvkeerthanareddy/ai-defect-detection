"""Public marketing pages — no authentication required."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from web.database import get_session
from web.models import Inspection, User
from web.security import get_current_user
from web.services.inference import models_available, pipeline_summary
from web.templating import templates

router = APIRouter(tags=["public"])

# The six categories the deployed models were trained on, with the plain-language
# explanation an operator (or a visiting customer) would need.
DEFECT_CATALOGUE = [
    {
        "name": "Crazing",
        "slug": "crazing",
        "description": "Fine network of surface cracks, usually caused by thermal stress during cooling.",
        "impact": "Weakens the surface and propagates under load.",
    },
    {
        "name": "Inclusion",
        "slug": "inclusion",
        "description": "Non-metallic material rolled into the surface during processing.",
        "impact": "Creates stress concentrations and rejects coating adhesion.",
    },
    {
        "name": "Patches",
        "slug": "patches",
        "description": "Irregular discoloured regions from uneven oxide or coating coverage.",
        "impact": "Cosmetic rejection and inconsistent corrosion resistance.",
    },
    {
        "name": "Pitted surface",
        "slug": "pitted_surface",
        "description": "Clusters of small cavities, typically corrosion related.",
        "impact": "Reduces effective thickness and seeds further corrosion.",
    },
    {
        "name": "Rolled-in scale",
        "slug": "rolled-in_scale",
        "description": "Oxide scale pressed into the strip by the rolling mill.",
        "impact": "Flakes off downstream, damaging tooling and finish.",
    },
    {
        "name": "Scratches",
        "slug": "scratches",
        "description": "Linear mechanical damage from handling or tooling contact.",
        "impact": "Directional weakness and visible finish defects.",
    },
]

CAPABILITIES = [
    {
        "title": "Automated classification",
        "icon": "🔍",
        "body": (
            "A fine-tuned convolutional network identifies which of six defect "
            "categories is present, replacing a subjective visual judgement with a "
            "repeatable one."
        ),
    },
    {
        "title": "Defect localisation",
        "icon": "🎯",
        "body": (
            "A YOLOv8 detector draws bounding boxes so an operator can verify the "
            "call and the defect can be mapped back to a position on the coil."
        ),
    },
    {
        "title": "Auditable decisions",
        "icon": "🧾",
        "body": (
            "Every surface receives a PASS, FAIL or REVIEW verdict with a severity "
            "band. Low-confidence predictions are routed to a human rather than "
            "being silently auto-classified."
        ),
    },
    {
        "title": "Role-based access",
        "icon": "🔐",
        "body": (
            "Operators run inspections, QA Managers review and can overturn "
            "verdicts, Administrators manage accounts. Every action is logged."
        ),
    },
    {
        "title": "Reports and analytics",
        "icon": "📊",
        "body": (
            "Defect distribution, verdict trends, reviewer agreement and per-shift "
            "throughput, exportable as CSV for downstream quality systems."
        ),
    },
    {
        "title": "Full traceability",
        "icon": "📌",
        "body": (
            "Original image, model output, confidence, reviewer identity and "
            "timestamp are retained for every inspection."
        ),
    },
]


SHOWCASE_MANIFEST = (
    Path(__file__).resolve().parent.parent / "static" / "img" / "showcase" / "manifest.json"
)


@lru_cache(maxsize=1)
def load_showcase() -> List[dict]:
    """Read the before/after gallery written by scripts/make_showcase.py.

    Cached because it is static once generated and the landing page is the most
    requested route. Missing or malformed means the gallery simply does not
    render — the page must not 500 because a decorative asset was never built.
    """
    if not SHOWCASE_MANIFEST.exists():
        return []
    try:
        with open(SHOWCASE_MANIFEST, "r", encoding="utf-8") as fh:
            entries = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return []

    return [
        entry
        for entry in entries
        if isinstance(entry, dict) and entry.get("before") and entry.get("after")
    ]


@router.get("/", response_class=HTMLResponse)
def home(
    request: Request,
    session: Session = Depends(get_session),
    user: Optional[User] = Depends(get_current_user),
) -> HTMLResponse:
    """Company landing page.

    Shows live platform counters when data exists so the page is not purely
    static copy, but never leaks per-inspection detail to anonymous visitors.
    """
    total_inspections = session.scalar(select(func.count(Inspection.id))) or 0
    defects_found = (
        session.scalar(
            select(func.count(Inspection.id)).where(Inspection.verdict == "FAIL")
        )
        or 0
    )

    # The catalogue and the showcase used to be two sections showing the same six
    # images. Merging the model output into the catalogue cards keeps the
    # before/after comparison and removes the duplicate section.
    showcase = load_showcase()
    by_slug = {entry["defect"]: entry for entry in showcase}
    defects = [
        {**defect, "shot": by_slug.get(defect["slug"])}
        for defect in DEFECT_CATALOGUE
    ]

    return templates.TemplateResponse(
        request,
        "public/home.html",
        {
            "user": user,
            "capabilities": CAPABILITIES,
            "defects": defects,
            "showcase": showcase,
            "stats": {
                "inspections": total_inspections,
                "defects": defects_found,
                "classes": len(DEFECT_CATALOGUE),
            },
            "models": models_available(),
        },
    )


@router.get("/technology", response_class=HTMLResponse)
def technology(
    request: Request, user: Optional[User] = Depends(get_current_user)
) -> HTMLResponse:
    """How the system works, including its documented limitations.

    Thresholds and preprocessing sizes are read from the live config rather than
    written into the template, so this page cannot drift from the real pipeline.
    """
    return templates.TemplateResponse(
        request,
        "public/technology.html",
        {
            "user": user,
            "models": models_available(),
            "pipeline": pipeline_summary(),
        },
    )
