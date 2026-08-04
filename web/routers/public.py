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
# Every category the deployed models are trained on, with the plain-language
# explanation an operator (or a visiting customer) would need. Grouped by the
# corpus each came from, because the two describe different process stages.
DEFECT_CATALOGUE = [
    # --- hot-rolled strip surface (NEU-DET) ----------------------------------
    {
        "name": "Crazing",
        "slug": "crazing",
        "group": "Rolled strip surface",
        "description": "Fine network of surface cracks, usually caused by thermal stress during cooling.",
        "impact": "Weakens the surface and propagates under load.",
    },
    {
        "name": "Inclusion",
        "slug": "inclusion",
        "group": "Rolled strip surface",
        "description": "Non-metallic material or foreign matter rolled into the surface.",
        "impact": "Creates stress concentrations and rejects coating adhesion.",
    },
    {
        "name": "Patches",
        "slug": "patches",
        "group": "Rolled strip surface",
        "description": "Irregular discoloured regions from uneven oxide or coating coverage.",
        "impact": "Cosmetic rejection and inconsistent corrosion resistance.",
    },
    {
        "name": "Pitted surface",
        "slug": "pitted_surface",
        "group": "Rolled strip surface",
        "description": "Clusters of small cavities, typically corrosion related.",
        "impact": "Reduces effective thickness and seeds further corrosion.",
    },
    {
        "name": "Rolled-in scale",
        "slug": "rolled-in_scale",
        "group": "Rolled strip surface",
        "description": "Oxide scale pressed into the strip by the rolling mill.",
        "impact": "Flakes off downstream, damaging tooling and finish.",
    },
    {
        "name": "Scratches",
        "slug": "scratches",
        "group": "Rolled strip surface",
        "description": "Linear mechanical damage from handling or tooling contact.",
        "impact": "Directional weakness and visible finish defects.",
    },
    # --- sheet metal, full-plate imagery (GC10-DET) --------------------------
    {
        "name": "Punching hole",
        "slug": "punching_hole",
        "group": "Sheet forming and handling",
        "description": "Hole punched through the sheet by a press misfeed or tooling fault.",
        "impact": "Structural discontinuity — the affected length is scrapped.",
    },
    {
        "name": "Weld line",
        "slug": "weld_line",
        "group": "Sheet forming and handling",
        "description": "Visible seam where two coils were joined before processing.",
        "impact": "Properties differ across the seam; usually trimmed out.",
    },
    {
        "name": "Crescent gap",
        "slug": "crescent_gap",
        "group": "Sheet forming and handling",
        "description": "Crescent-shaped loss of material at the strip edge.",
        "impact": "Edge cracks initiate here and propagate during forming.",
    },
    {
        "name": "Crease",
        "slug": "crease",
        "group": "Sheet forming and handling",
        "description": "Fold mark left by mishandling or uneven coiling.",
        "impact": "Permanent deformation; the sheet fails on forming.",
    },
    {
        "name": "Waist folding",
        "slug": "waist_folding",
        "group": "Sheet forming and handling",
        "description": "Transverse fold running across the width of the strip.",
        "impact": "Severe geometric defect — normally scrap.",
    },
    {
        "name": "Rolled pit",
        "slug": "rolled_pit",
        "group": "Sheet forming and handling",
        "description": "Depression pressed into the surface by debris carried on a roll.",
        "impact": "Repeats at the roll circumference and thins the section locally.",
    },
    # --- surface contamination (GC10-DET) -----------------------------------
    {
        "name": "Water spot",
        "slug": "water_spot",
        "group": "Surface contamination",
        "description": "Residual water marks left after cooling or rinsing.",
        "impact": "Staining, and a localised corrosion risk in storage.",
    },
    {
        "name": "Oil spot",
        "slug": "oil_spot",
        "group": "Surface contamination",
        "description": "Lubricant or hydraulic oil contamination on the surface.",
        "impact": "Paint and coating adhesion fails over the affected area.",
    },
    {
        "name": "Silk spot",
        "slug": "silk_spot",
        "group": "Surface contamination",
        "description": "Fine silk-like streaking from uneven rolling or lubrication.",
        "impact": "Cosmetic rejection on any visible-surface application.",
    },
]

CAPABILITIES = [
    {
        "title": "Automated classification",
        "icon": "🔍",
        "body": (
            "A fine-tuned convolutional network identifies which of fifteen defect "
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


METRICS_DIR = Path(__file__).resolve().parent.parent.parent / "reports" / "metrics"


def _read_metrics(filename: str) -> Optional[dict]:
    path = METRICS_DIR / filename
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None


SHOWCASE_MANIFEST = (
    Path(__file__).resolve().parent.parent / "static" / "img" / "showcase" / "manifest.json"
)


def cfg_datasets() -> List[dict]:
    """How many source datasets the taxonomy is drawn from."""
    from src.config import load_config

    return load_config().datasets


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

    # Grouped for display: fifteen ungrouped cards is a wall, and the groups say
    # something real — they are different process stages, not arbitrary buckets.
    grouped_defects: List[dict] = []
    for defect in DEFECT_CATALOGUE:
        entry = {**defect, "shot": by_slug.get(defect["slug"])}
        # Deliberately not called "items": in a Jinja template `group.items`
        # resolves to the dict's own .items method rather than this key, and
        # `group.items | length` then fails on a bound method.
        if not grouped_defects or grouped_defects[-1]["name"] != defect["group"]:
            grouped_defects.append({"name": defect["group"], "defects": [entry]})
        else:
            grouped_defects[-1]["defects"].append(entry)

    return templates.TemplateResponse(
        request,
        "public/home.html",
        {
            "user": user,
            "capabilities": CAPABILITIES,
            "defect_groups": grouped_defects,
            "defects": DEFECT_CATALOGUE,
            "showcase": showcase,
            "stats": {
                "inspections": total_inspections,
                "defects": defects_found,
                "classes": len(DEFECT_CATALOGUE),
            },
            "models": models_available(),
            # Headline figures come from the metrics the training scripts wrote,
            # so the landing page cannot advertise a score the models no longer
            # achieve. per_dataset is used to show that adding a second corpus did
            # not cost the accuracy of the first.
            "classifier_metrics": _read_metrics("classifier_test_metrics.json"),
            "detector_metrics": _read_metrics("detector_metrics.json"),
            "per_dataset": _read_metrics("per_dataset_test_metrics.json"),
            "dataset_count": len(cfg_datasets()),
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
            # Read from the files the training scripts actually wrote, rather than
            # transcribed into the template — a hardcoded score goes stale the
            # first time the model is retrained.
            "classifier_metrics": _read_metrics("classifier_test_metrics.json"),
            "detector_metrics": _read_metrics("detector_metrics.json"),
        },
    )
