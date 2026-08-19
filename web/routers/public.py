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
    # --- sintered magnetic tile (MT-Defect) ----------------------------------
    # A different product entirely, and that is the point: the same pipeline runs
    # on pressed ferrite components with their own optics, lighting and failure
    # physics, which is the honest test of whether this generalises beyond steel.
    {
        "name": "Blowhole",
        "slug": "blowhole",
        "group": "Sintered component",
        "description": "Gas porosity from air trapped in the powder during pressing.",
        "impact": "The tile fractures under clamping load during assembly.",
    },
    {
        "name": "Break",
        "slug": "break",
        "group": "Sintered component",
        "description": "Fracture from mechanical overload in pressing, demoulding or handling.",
        "impact": "Scrap — the part cannot carry any load.",
    },
    {
        "name": "Crack",
        "slug": "crack",
        "group": "Sintered component",
        "description": "Stress cracking from too fast a heating or cooling ramp in the kiln.",
        "impact": "Propagates in service; a latent field failure if it ships.",
    },
    {
        "name": "Fray",
        "slug": "fray",
        "group": "Sintered component",
        "description": "Edge chipping from a worn grinding wheel or excessive infeed.",
        "impact": "Out-of-tolerance edges and loose particles in the assembly.",
    },
    {
        "name": "Uneven grind",
        "slug": "uneven_grind",
        "group": "Sintered component",
        "description": "Non-uniform material removal from wheel wear or fixture play.",
        "impact": "Thickness variation outside tolerance; poor magnetic seating.",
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


# Answers a visiting quality manager would actually ask, including the ones with
# uncomfortable answers — a FAQ that only sells is worthless.
FAQS = [
    {
        "q": "Does it tell me what caused the defect?",
        "a": "Every finding carries the upstream process step that typically "
             "produces it and the team that owns that step — a punching hole "
             "routes to press tooling, an oil spot to mill lubrication. A defect "
             "name on its own does not tell a plant which machine to look at. "
             "These are the standard causes for each class and are offered as a "
             "starting hypothesis, not a diagnosis: the same mark can have more "
             "than one cause, and only your line knows its own history.",
    },
    {
        "q": "Does it say what to do with the material?",
        "a": "Yes — a verdict is not a decision. FAIL spans a water mark that can "
             "still be sold at a lower surface grade and a crack network that has "
             "to go back to melt, and those differ by orders of magnitude in cost. "
             "Each inspection resolves to release, downgrade, rework, scrap or "
             "hold, derived from the defect type, its severity and how much of the "
             "surface it covers. Anything the models cannot settle confidently is "
             "held for a person rather than disposed of automatically.",
    },
    {
        "q": "Will it warn me before a process fault costs a week of product?",
        "a": "That is what the rising-rate panel on the QA dashboard is for. Each "
             "defect type is compared against its own recent baseline rather than "
             "a fixed threshold, because the meaningful rates differ by an order "
             "of magnitude across classes — a 2% weld-line rate is routine and a "
             "2% crack rate is an emergency. A type climbing against its own "
             "history is surfaced with the owning team and the first thing to "
             "check.",
    },
    {
        "q": "What defects can it detect?",
        "a": "Twenty categories across four process stages: rolled strip surface "
             "faults (crazing, inclusion, patches, pitted surface, rolled-in "
             "scale, scratches), sheet forming damage (punching holes, weld "
             "lines, crescent gaps, creases, waist folding, rolled pits), surface "
             "contamination (water, oil and silk spots) and sintered-component "
             "faults (blowholes, breaks, cracks, fraying, uneven grinding). A "
             "twenty-first class marks a surface as verified defect-free. One "
             "image can carry several at once — about 15% of real surfaces do — "
             "and every type found is reported, not just the strongest.",
    },
    {
        "q": "Can it find more than one defect on the same plate?",
        "a": "Yes. About 15% of real surfaces carry more than one defect type, so "
             "the classifier uses independent per-class outputs rather than "
             "picking a single winner, and the detector boxes every region it "
             "finds. Each inspection lists every defect type present, with "
             "whether the evidence came from a drawn box, the classifier, or both.",
    },
    {
        "q": "Can it tell me a plate is good?",
        "a": "Partly, and the boundary matters. The training set now includes 952 "
             "verified defect-free magnetic tiles, so for that product line the "
             "classifier positively recognises a clean surface rather than merely "
             "failing to find a defect. Steel is different: every steel image in "
             "the corpus contains a defect, so a clean strip still reaches PASS "
             "only by the older route — the detector finds no region and no "
             "confident classification contradicts it. Feed in clean images from "
             "your own line and steel gets the same treatment. If the classifier "
             "ever calls a surface both clean and defective, that contradiction is "
             "sent to a human rather than resolved by taking the larger score.",
    },
    {
        "q": "How accurate is it?",
        "a": "91.1% accuracy and 0.868 macro-F1 across all fifteen classes on a "
             "held-out split. On the original six rolled-strip classes it is "
             "97.7% — adding nine new categories did not cost accuracy on the "
             "ones that already worked. Thin classes are weaker: rolled pit has "
             "only 31 training images, and its score should be read as "
             "provisional.",
    },
    {
        "q": "What happens when the model is unsure?",
        "a": "It refuses to guess. Confidence is placed in one of three bands, "
             "and only the top band is acted on automatically. Anything less "
             "certain is routed to a quality engineer with the image and boxes "
             "already assembled. Low confidence means 'unknown', never "
             "'defective' — so uncertainty never causes an automatic rejection.",
    },
    {
        "q": "Which image formats can I upload?",
        "a": "Any common image format: JPG, PNG, BMP, TIFF, WEBP, GIF, HEIC and "
             "more, up to 25 MB each and 100 per batch. Acceptance is decided by "
             "decoding the file rather than trusting its extension, so an "
             "unusually-named image still works and a mislabelled non-image is "
             "still refused.",
    },
    {
        "q": "Will it work on my production line?",
        "a": "Not without recalibration. The models are trained on two public "
             "industrial datasets, and different lighting, cameras or steel "
             "grades shift the picture enough to matter. Benchmark accuracy is "
             "not evidence of transfer. A deployment starts by collecting "
             "labelled images — including defect-free ones — from the actual line.",
    },
    {
        "q": "Who can see and change what?",
        "a": "Three roles. Operators run inspections and see only their own. QA "
             "Managers see everything and are the only role that can confirm or "
             "overturn a verdict. Administrators manage accounts and read the "
             "audit log. Permissions are enforced on the server, not by hiding "
             "buttons.",
    },
    {
        "q": "Is there an audit trail?",
        "a": "Yes, and it is append-only. Every inspection keeps the image, the "
             "model's verdict, the confidence, the reason it was reached, and — "
             "if reviewed — the human decision beside the model's rather than "
             "replacing it. Sign-ins, failed sign-ins, reviews and account "
             "changes are all recorded.",
    },
    {
        "q": "How do you know the accuracy figures are real?",
        "a": "Because the first model scored a perfect 100% and we did not "
             "believe it. An audit found duplicated surfaces scattered across "
             "training and test; the split was rebuilt so near-duplicates stay "
             "together, and the honest figure emerged. That audit now runs on "
             "every commit — the combined dataset contains over 15,000 "
             "near-duplicate pairs, and none of them crosses a split.",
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
            "faqs": FAQS,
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
