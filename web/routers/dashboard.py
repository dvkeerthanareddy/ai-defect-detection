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

import json
from datetime import timedelta, timezone
from typing import Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from pathlib import Path

from web.config import settings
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


def _defect_type_counts(session: Session, *filters) -> Dict[str, int]:
    """How many surfaces carried each defect type.

    Deliberately not a group-by on ``predicted_class``: that names one class per
    surface, so a plate with a weld line *and* a punching hole is counted under
    whichever scored higher and the other defect vanishes from the plant's numbers.

    The per-type data lives in a JSON column, so the counting happens in Python
    rather than SQL. That is a considered trade: the aggregate only ever runs over a
    bounded window (a shift, a week), and correctness matters more here than pushing
    the loop into SQLite with ``json_each`` — which would also lose the fallback for
    rows written before the column existed.
    """
    counts: Dict[str, int] = {}
    rows = session.execute(
        select(
            Inspection.present_defects_json,
            Inspection.predicted_class,
        ).where(*filters)
    ).all()
    for payload, predicted in rows:
        if payload:
            names = list(json.loads(payload))
        elif predicted:
            names = [predicted]          # legacy row: the single class is all we have
        else:
            continue
        for name in names:
            counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))


def _co_occurrence(session: Session, *filters, limit: int = 5) -> List[Tuple[str, int]]:
    """Defect types that keep appearing on the same surface.

    A recurring pair is usually one upstream cause showing two symptoms, which is
    the difference between fixing a process and repeatedly scrapping plate.
    """
    pairs: Dict[str, int] = {}
    for (payload,) in session.execute(
        select(Inspection.present_defects_json)
        .where(*filters)
        .where(Inspection.present_defects_json.isnot(None))
    ).all():
        names = sorted(json.loads(payload))
        if len(names) < 2:
            continue
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                key = f"{first} + {second}"
                pairs[key] = pairs.get(key, 0) + 1
    return sorted(pairs.items(), key=lambda kv: kv[1], reverse=True)[:limit]


def _daily_series(session: Session, days: int, *filters) -> List[dict]:
    """Per-day inspection and failure counts, oldest first, with no gaps.

    Days with no inspections are emitted as zeroes rather than omitted — a trend
    chart that silently drops quiet days makes a shutdown look like steady output.
    """
    now = utcnow()
    start = (now - timedelta(days=days - 1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    verdict = _final_verdict_column()
    rows = session.execute(
        select(
            func.date(Inspection.created_at),
            func.count(Inspection.id),
            func.sum(case((verdict == Verdict.FAIL, 1), else_=0)),
        )
        .where(*filters)
        .where(Inspection.created_at >= start)
        .group_by(func.date(Inspection.created_at))
    ).all()
    by_day = {str(day): (int(total), int(fails or 0)) for day, total, fails in rows}

    series: List[dict] = []
    for offset in range(days):
        day = (start + timedelta(days=offset)).date()
        total, fails = by_day.get(str(day), (0, 0))
        series.append(
            {
                "label": day.strftime("%d %b"),
                "short": day.strftime("%a"),
                "total": total,
                "fails": fails,
                "fail_rate": (fails / total) if total else 0.0,
            }
        )
    return series


def _hourly_series(session: Session, hours: int, *filters) -> List[dict]:
    """Inspections per hour over the recent past — the shift's own rhythm."""
    now = utcnow().replace(minute=0, second=0, microsecond=0)
    start = now - timedelta(hours=hours - 1)
    verdict = _final_verdict_column()
    rows = session.execute(
        select(
            func.strftime("%Y-%m-%d %H", Inspection.created_at),
            func.count(Inspection.id),
            func.sum(case((verdict == Verdict.FAIL, 1), else_=0)),
        )
        .where(*filters)
        .where(Inspection.created_at >= start)
        .group_by(func.strftime("%Y-%m-%d %H", Inspection.created_at))
    ).all()
    by_hour = {key: (int(total), int(fails or 0)) for key, total, fails in rows}

    series: List[dict] = []
    for offset in range(hours):
        moment = start + timedelta(hours=offset)
        total, fails = by_hour.get(moment.strftime("%Y-%m-%d %H"), (0, 0))
        series.append(
            {"label": moment.strftime("%H:00"), "total": total, "fails": fails}
        )
    return series


def _band_mix(session: Session, *filters) -> Dict[str, int]:
    """How many surfaces landed in each confidence band.

    This is the automation-rate view: the high band is what the system decided by
    itself, and everything else is work it handed back to a person.
    """
    mix = {"high": 0, "medium": 0, "low": 0, "unknown": 0}
    for band, count in session.execute(
        select(Inspection.confidence_band, func.count(Inspection.id))
        .where(*filters)
        .group_by(Inspection.confidence_band)
    ).all():
        mix[band if band in mix else "unknown"] += count
    return mix


def _multi_defect_share(session: Session, *filters) -> dict:
    """What fraction of surfaces carry more than one defect type."""
    total = 0
    multi = 0
    for (payload,) in session.execute(
        select(Inspection.present_defects_json).where(*filters)
    ).all():
        total += 1
        if payload and len(json.loads(payload)) > 1:
            multi += 1
    return {"surfaces": total, "multi": multi, "share": (multi / total) if total else 0.0}


def _disposition_mix(session: Session, *filters) -> Dict[str, dict]:
    """What the material actually costs, not just how much of it failed.

    A reject rate treats a water mark that can still be sold at a lower grade and a
    crack that goes back to melt as the same event. They are not remotely the same
    event, and a quality manager's decisions turn on the difference.
    """
    from web.knowledge import DISPOSITIONS

    mix: Dict[str, dict] = {
        key: {**meta, "key": key, "count": 0} for key, meta in DISPOSITIONS.items()
    }
    for item in session.scalars(select(Inspection).where(*filters)):
        mix[item.disposition["key"]]["count"] += 1
    return mix


def _process_alarms(
    session: Session,
    *,
    window_days: int = 7,
    baseline_days: int = 21,
    min_occurrences: int = 3,
    rise_factor: float = 1.5,
) -> List[dict]:
    """Defect types whose rate has climbed against their own recent baseline.

    The problem this exists for: one defective plate is noise, but the same defect
    on a growing share of production is a process fault quietly bleeding money, and
    plants typically discover it only after scrapping a week of product.

    Each defect is compared against *its own* history rather than a fixed
    threshold, because the meaningful rates differ by an order of magnitude across
    classes — a 2% weld-line rate is normal and a 2% crack rate is an emergency.
    A rate is only reported when it is built on at least ``min_occurrences``
    surfaces, so a single bad plate in a quiet hour cannot raise an alarm.
    """
    now = utcnow()
    window_start = now - timedelta(days=window_days)
    baseline_start = window_start - timedelta(days=baseline_days)

    recent_total = (
        session.scalar(
            select(func.count(Inspection.id)).where(Inspection.created_at >= window_start)
        )
        or 0
    )
    baseline_total = (
        session.scalar(
            select(func.count(Inspection.id)).where(
                Inspection.created_at >= baseline_start,
                Inspection.created_at < window_start,
            )
        )
        or 0
    )
    if not recent_total or not baseline_total:
        return []

    recent = _defect_type_counts(session, Inspection.created_at >= window_start)
    baseline = _defect_type_counts(
        session,
        Inspection.created_at >= baseline_start,
        Inspection.created_at < window_start,
    )

    from web.knowledge import knowledge_for

    alarms: List[dict] = []
    for name, count in recent.items():
        if count < min_occurrences:
            continue
        recent_rate = count / recent_total
        baseline_count = baseline.get(name, 0)
        baseline_rate = baseline_count / baseline_total

        # A defect with no history at all is newly appearing, which is worth
        # raising on its own — there is no ratio to compute, so it is flagged
        # explicitly rather than dividing by zero.
        if baseline_rate == 0:
            alarms.append(
                {
                    "defect": name,
                    "recent_rate": recent_rate,
                    "baseline_rate": 0.0,
                    "factor": None,
                    "count": count,
                    "new": True,
                    "owner": (knowledge_for(name) or {}).get("owner", "—"),
                    "action": (knowledge_for(name) or {}).get("action", ""),
                }
            )
            continue

        if recent_rate >= baseline_rate * rise_factor:
            alarms.append(
                {
                    "defect": name,
                    "recent_rate": recent_rate,
                    "baseline_rate": baseline_rate,
                    "factor": recent_rate / baseline_rate,
                    "count": count,
                    "new": False,
                    "owner": (knowledge_for(name) or {}).get("owner", "—"),
                    "action": (knowledge_for(name) or {}).get("action", ""),
                }
            )

    alarms.sort(key=lambda a: (a["factor"] is None, -(a["factor"] or 0)))
    return alarms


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

    # An operator's fail rate on its own says nothing — 12% is alarming on a good
    # line and excellent on a bad coil. Comparing it against the plant over the same
    # window is what makes it actionable, and a persistent gap usually means the
    # camera or lighting at this station, not the steel.
    plant_verdicts = _verdict_counts(session, Inspection.created_at >= now - timedelta(days=7))
    plant_week_total = sum(plant_verdicts.values())

    # How often a reviewer disagreed with the model on *this operator's* surfaces.
    my_reviewed = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(*mine)
            .where(Inspection.review_verdict.isnot(None))
        )
        or 0
    )
    my_overturned = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(*mine)
            .where(Inspection.review_verdict.isnot(None))
            .where(Inspection.review_verdict != Inspection.verdict)
        )
        or 0
    )

    return {
        "metrics": {
            "total": total,
            "today": today,
            "week_total": week_total,
            "fail_rate": (verdicts["FAIL"] / week_total) if week_total else 0.0,
            "plant_fail_rate": (
                (plant_verdicts["FAIL"] / plant_week_total) if plant_week_total else 0.0
            ),
            "awaiting": awaiting,
            "reviewed": my_reviewed,
            "overturned": my_overturned,
            "agreement": (
                ((my_reviewed - my_overturned) / my_reviewed) if my_reviewed else None
            ),
        },
        "verdicts": verdicts,
        "distribution": _defect_type_counts(session, *week),
        "dispositions": _disposition_mix(session, *week),
        "hourly": _hourly_series(session, 12, *mine),
        "bands": _band_mix(session, *week),
        "multi": _multi_defect_share(session, *week),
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

    # Overturns split by direction. These are two different failures with two
    # different costs, and one blended "agreement" number hides both:
    #   * model FAIL -> human PASS  = a false reject; good plate nearly scrapped
    #   * model PASS/REVIEW -> human FAIL = an escape; bad plate nearly shipped
    # Escapes are the expensive kind, so they are counted separately.
    false_rejects = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(Inspection.verdict == Verdict.FAIL)
            .where(Inspection.review_verdict == Verdict.PASS)
        )
        or 0
    )
    escapes = (
        session.scalar(
            select(func.count(Inspection.id))
            .where(Inspection.verdict.in_([Verdict.PASS, Verdict.REVIEW]))
            .where(Inspection.review_verdict == Verdict.FAIL)
        )
        or 0
    )

    # Queue age buckets. A queue length alone cannot show that something has been
    # sitting for two days, which is the thing that actually causes a hold-up.
    now_utc = utcnow()
    buckets = [
        ("under 1h", timedelta(hours=1)),
        ("1-4h", timedelta(hours=4)),
        ("4-24h", timedelta(hours=24)),
    ]
    queue_ages = {label: 0 for label, _ in buckets}
    queue_ages["over 24h"] = 0
    oldest_hours: Optional[float] = None
    for (created,) in session.execute(
        select(Inspection.created_at)
        .where(Inspection.review_verdict.is_(None))
        .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
    ).all():
        # SQLite hands back a naive datetime even for a timezone-aware column, so
        # it is stamped as UTC on read — the same convention web.templating uses.
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        age = now_utc - created
        for label, limit in buckets:
            if age < limit:
                queue_ages[label] += 1
                break
        else:
            queue_ages["over 24h"] += 1
        hours = age.total_seconds() / 3600
        if oldest_hours is None or hours > oldest_hours:
            oldest_hours = hours

    bands = _band_mix(session, *week)
    band_total = sum(bands.values())

    return {
        "metrics": {
            "total": total,
            "week_total": week_total,
            "fail_rate": (verdicts["FAIL"] / week_total) if week_total else 0.0,
            "pending": pending,
            "agreement": ((reviewed - overturned) / reviewed) if reviewed else None,
            "reviewed": reviewed,
            "overturned": overturned,
            "false_rejects": false_rejects,
            "escapes": escapes,
            # Share of surfaces the system settled without a person. This is the
            # number that says whether the tool is actually saving inspection time.
            "automation_rate": (bands["high"] / band_total) if band_total else 0.0,
            "oldest_hours": oldest_hours,
        },
        "verdicts": verdicts,
        "distribution": _defect_type_counts(session, *week),
        "alarms": _process_alarms(session),
        "dispositions": _disposition_mix(session, *week),
        "pairs": _co_occurrence(session, *week),
        "trend": _daily_series(session, 14),
        "bands": bands,
        "queue_ages": queue_ages,
        "multi": _multi_defect_share(session, *week),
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

    # Latency percentiles, not a mean. Inference time is right-skewed — a handful of
    # large plates drag the average up — so a mean makes a responsive system look
    # slow and hides the tail an operator actually waits on.
    latencies = sorted(
        value
        for (value,) in session.execute(
            select(Inspection.latency_ms).where(Inspection.latency_ms.isnot(None))
        ).all()
        if value is not None
    )

    def percentile(fraction: float) -> Optional[float]:
        if not latencies:
            return None
        index = min(int(round(fraction * (len(latencies) - 1))), len(latencies) - 1)
        return latencies[index]

    # Storage, because an inspection system quietly fills a disk with images and
    # then stops accepting uploads. Measured from the files on disk rather than a
    # running total in the database, which would drift after any manual cleanup.
    upload_bytes = 0
    upload_count = 0
    upload_dir = settings.upload_dir
    if upload_dir.exists():
        for path in upload_dir.rglob("*"):
            if path.is_file():
                upload_bytes += path.stat().st_size
                upload_count += 1
    database_bytes = 0
    if settings.database_url.startswith("sqlite:///"):
        db_path = Path(settings.database_url.removeprefix("sqlite:///"))
        # WAL mode keeps recent writes in a sidecar file, so sizing only the main
        # database reports a few kilobytes for a database holding thousands of rows.
        for suffix in ("", "-wal", "-shm"):
            sidecar = db_path.with_name(db_path.name + suffix)
            if sidecar.exists():
                database_bytes += sidecar.stat().st_size

    # Which actions the audit log is actually recording — an unusual mix (a spike in
    # user_deleted, say) is the signal an administrator is here to notice.
    action_mix = [
        {"action": action, "count": count}
        for action, count in session.execute(
            select(AuditLog.action, func.count(AuditLog.id))
            .where(AuditLog.timestamp >= now - timedelta(days=7))
            .group_by(AuditLog.action)
            .order_by(func.count(AuditLog.id).desc())
            .limit(8)
        ).all()
    ]

    # Volume per user, so an administrator can see who is actually using the system
    # rather than only who has an account.
    per_user = [
        {"name": full_name, "username": username, "role": role.value, "count": count}
        for full_name, username, role, count in session.execute(
            select(User.full_name, User.username, User.role, func.count(Inspection.id))
            .join(Inspection, Inspection.created_by_id == User.id)
            .group_by(User.id)
            .order_by(func.count(Inspection.id).desc())
            .limit(6)
        ).all()
    ]

    # Failed logins by hour over the last day. A brute-force attempt looks like a
    # cluster in one hour; a user who forgot their password looks like two or three
    # spread out, and the shape is what distinguishes them.
    login_failures = []
    since = now - timedelta(hours=23)
    by_hour = {
        key: count
        for key, count in session.execute(
            select(func.strftime("%Y-%m-%d %H", AuditLog.timestamp), func.count(AuditLog.id))
            .where(AuditLog.action == "login_failed")
            .where(AuditLog.timestamp >= since)
            .group_by(func.strftime("%Y-%m-%d %H", AuditLog.timestamp))
        ).all()
    }
    base = since.replace(minute=0, second=0, microsecond=0)
    for offset in range(24):
        moment = base + timedelta(hours=offset)
        login_failures.append(
            {
                "label": moment.strftime("%H:00"),
                "count": by_hour.get(moment.strftime("%Y-%m-%d %H"), 0),
            }
        )

    return {
        "metrics": {
            "users_total": users_total,
            "users_active": users_active,
            "inspections_total": inspections_total,
            "audit_total": audit_total,
            "failed_logins": failed_logins,
            "locked": locked,
            "latency_p50": percentile(0.50),
            "latency_p95": percentile(0.95),
            "latency_max": latencies[-1] if latencies else None,
            "latency_samples": len(latencies),
            "upload_bytes": upload_bytes,
            "upload_count": upload_count,
            "database_bytes": database_bytes,
        },
        "by_role": by_role,
        "action_mix": action_mix,
        "per_user": per_user,
        "login_failures": login_failures,
        "volume": _daily_series(session, 14),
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
