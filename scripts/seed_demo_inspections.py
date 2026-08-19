"""Populate the web database with a plausible fortnight of inspection history.

WHY THIS EXISTS
---------------
Every analytics panel in the dashboards — the 14-day trend, queue ageing, overturn
directions, defect co-occurrence — needs history to say anything. A freshly seeded
database has three users and no inspections, so the whole analytics half of the
product renders as "no data" and cannot be demonstrated or reviewed.

WHAT IS REAL AND WHAT IS NOT
----------------------------
* **The predictions are real.** Each row comes from running the trained models over
  a held-out *test* image — never a training image — so the defect types, scores,
  confidence bands and verdicts are genuine model output.
* **The timestamps are synthetic.** They are spread backwards over the requested
  window so the trend charts have a shape. No claim is made that a plant produced
  this volume.
* **The reviews are synthetic.** A fraction of queued surfaces are marked reviewed,
  including a few deliberate overturns in both directions, so the agreement and
  escape figures are exercised. The notes say so in plain text.

Because of that mix this is a **demo and development** tool. It refuses to run when
``APP_ENV=production``, and every row it writes carries a note marking it as seeded
so it can never be mistaken for plant data in a report.

Usage
-----
    python scripts/seed_demo_inspections.py                  # 120 rows over 14 days
    python scripts/seed_demo_inspections.py --count 60 --days 7
    python scripts/seed_demo_inspections.py --purge          # remove seeded rows
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import timedelta
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from src.config import load_config  # noqa: E402
from web.config import settings  # noqa: E402
from web.database import SessionLocal, init_database  # noqa: E402
from web.models import Batch, Inspection, Role, User, Verdict, utcnow  # noqa: E402

# Written into review_notes and batch notes so a seeded row is always identifiable,
# including after an export. Purging matches on this exact string.
SEED_MARKER = "[seeded demo data]"


def _test_images(limit: int) -> List[Path]:
    """Held-out test images only.

    Seeding from the training split would produce inflated confidences that make the
    demo dashboards look better than the model is.
    """
    cfg = load_config()
    split_dir = cfg.path("processed_dir") / "test"
    if not split_dir.exists():
        raise SystemExit(
            f"No prepared test split at {split_dir}. Run `python -m src.prepare_data` first."
        )

    per_class: List[List[Path]] = []
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        files = sorted(
            p
            for p in class_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        if files:
            per_class.append(files)
    if not per_class:
        raise SystemExit(f"No images found under {split_dir}.")

    # Round-robin across classes so the seeded history spans the taxonomy instead of
    # being dominated by whichever class has the most test images.
    chosen: List[Path] = []
    index = 0
    while len(chosen) < limit:
        added = False
        for files in per_class:
            if index < len(files):
                chosen.append(files[index])
                added = True
                if len(chosen) == limit:
                    break
        if not added:
            break                      # exhausted every class
        index += 1
    return chosen


def purge(session) -> int:
    """Delete only rows this script created, identified by the marker."""
    rows = list(
        session.scalars(
            select(Inspection).where(Inspection.review_notes.like(f"%{SEED_MARKER}%"))
        )
    )
    for row in rows:
        for name in (row.stored_filename, row.annotated_filename):
            if name:
                target = settings.upload_dir / name
                if target.exists():
                    target.unlink()
        session.delete(row)

    batches = list(
        session.scalars(select(Batch).where(Batch.notes.like(f"%{SEED_MARKER}%")))
    )
    for batch in batches:
        session.delete(batch)
    session.commit()
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=120, help="inspections to create")
    parser.add_argument("--days", type=int, default=14, help="window to spread over")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--purge", action="store_true", help="delete seeded rows and exit"
    )
    args = parser.parse_args()

    if settings.is_production:
        raise SystemExit(
            "Refusing to run: APP_ENV is production. This writes synthetic history "
            "and must never touch a real inspection record."
        )

    init_database()

    with SessionLocal() as session:
        if args.purge:
            removed = purge(session)
            print(f"Removed {removed} seeded inspection(s).")
            return

        operators = list(
            session.scalars(select(User).where(User.role == Role.OPERATOR))
        )
        reviewers = list(
            session.scalars(select(User).where(User.role == Role.QA_MANAGER))
        )
        if not operators:
            raise SystemExit("No operator accounts found. Start the app once to seed users.")

        # Imported here, not at module scope: loading the models takes several
        # seconds and --purge must not pay for it.
        from web.services.inference import run_inspection

        images = _test_images(args.count)
        if len(images) < args.count:
            print(
                f"Note: only {len(images)} test images available; "
                f"seeding {len(images)} rows instead of {args.count}."
            )

        rng = random.Random(args.seed)
        now = utcnow()
        window = timedelta(days=args.days)
        created: List[Inspection] = []

        for position, path in enumerate(images):
            payload = path.read_bytes()
            try:
                result, stored, annotated, latency_ms = run_inspection(
                    path.name, payload, conf_threshold=0.25
                )
            except Exception as exc:                      # noqa: BLE001
                print(f"  skipped {path.name}: {exc}")
                continue

            # Spread evenly across the window, then jitter within the day so the
            # hourly panels are not a single spike at midnight. Weighted towards
            # working hours because that is when a line is actually inspected.
            fraction = position / max(len(images) - 1, 1)
            day_offset = window * (1 - fraction)
            hour = rng.choices(
                population=list(range(24)),
                weights=[1 if h < 6 or h > 21 else 6 for h in range(24)],
                k=1,
            )[0]
            stamp = (now - day_offset).replace(
                hour=hour, minute=rng.randint(0, 59), second=rng.randint(0, 59)
            )
            if stamp > now:
                stamp = now - timedelta(minutes=rng.randint(1, 90))

            operator = operators[position % len(operators)]
            inspection = Inspection(
                original_filename=path.name,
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
                created_at=stamp,
                created_by_id=operator.id,
            )
            session.add(inspection)
            created.append(inspection)

            if len(created) % 20 == 0:
                print(f"  {len(created)}/{len(images)}")

        session.flush()

        # Reviews. Older items get reviewed and recent ones are left queued, which is
        # what a real queue looks like and is what makes the ageing panel meaningful.
        reviewable = [
            item
            for item in created
            if item.verdict in (Verdict.REVIEW, Verdict.FAIL)
        ]
        reviewable.sort(key=lambda item: item.created_at)
        cutoff = int(len(reviewable) * 0.65)
        reviewed = overturned = 0

        for position, item in enumerate(reviewable[:cutoff]):
            if not reviewers:
                break
            reviewer = reviewers[position % len(reviewers)]
            # Mostly confirmations, with a minority of overturns in both directions
            # so the escape and false-reject counters are both exercised.
            roll = rng.random()
            if roll < 0.12:
                decision = Verdict.PASS if item.verdict is Verdict.FAIL else Verdict.FAIL
                overturned += 1
                note = "Overturned on re-inspection."
            else:
                decision = item.verdict if item.verdict is Verdict.FAIL else Verdict.FAIL
                note = "Model verdict confirmed on re-inspection."

            item.review_verdict = decision
            item.reviewed_by_id = reviewer.id
            item.reviewed_at = item.created_at + timedelta(
                minutes=rng.randint(20, 600)
            )
            item.review_notes = f"{note} {SEED_MARKER}"
            reviewed += 1

        # Unreviewed rows still need the marker, or --purge could not find them.
        for item in created:
            if not item.review_notes:
                item.review_notes = SEED_MARKER

        session.commit()

        multi = sum(
            1
            for item in created
            if item.present_defects_json and len(json.loads(item.present_defects_json)) > 1
        )
        print(
            f"\nSeeded {len(created)} inspection(s) over {args.days} days.\n"
            f"  reviewed        : {reviewed} ({overturned} overturned)\n"
            f"  multi-defect    : {multi}\n"
            f"  still queued    : {len(reviewable) - cutoff}\n"
            f"Every row is tagged {SEED_MARKER!r}; "
            f"remove them with --purge."
        )


if __name__ == "__main__":
    main()
