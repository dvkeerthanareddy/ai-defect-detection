"""Shared Jinja2 environment.

Kept in its own module so routers and the exception handlers use the same
environment, and so template globals/filters are registered exactly once.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi.templating import Jinja2Templates

from web.config import settings
from web.models import Role, Verdict

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


def format_datetime(value: Optional[datetime], fmt: str = "%d %b %Y, %H:%M") -> str:
    if value is None:
        return "—"
    # Rows written before timezone awareness was enforced may be naive.
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.strftime(fmt)


def time_ago(value: Optional[datetime]) -> str:
    if value is None:
        return "never"
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    seconds = (datetime.now(timezone.utc) - value).total_seconds()
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    if seconds < 604800:
        return f"{int(seconds // 86400)} d ago"
    return format_datetime(value, "%d %b %Y")


def percent(value: Optional[float], digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%"


def verdict_class(verdict: Any) -> str:
    """CSS modifier for a verdict badge."""
    name = verdict.value if isinstance(verdict, Verdict) else str(verdict)
    return {
        "PASS": "badge--pass",
        "FAIL": "badge--fail",
        "REVIEW": "badge--review",
    }.get(name, "badge--neutral")


def severity_class(severity: str) -> str:
    return {
        "critical": "badge--fail",
        "major": "badge--warn",
        "minor": "badge--info",
        "unlocalised": "badge--neutral",
        "none": "badge--neutral",
    }.get(severity, "badge--neutral")


def filesize(value: object) -> str:
    """Bytes as something an administrator can read at a glance.

    Binary units (1024), because that is what `du` and Finder report for the same
    files — showing 15.0 MB next to a tool that says 14.2 MiB invites a bug report.
    """
    try:
        size = float(value or 0)
    except (TypeError, ValueError):
        return "—"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def defect_label(name: object) -> str:
    """Human-readable name for a taxonomy class id.

    The ids come straight from the source datasets ("rolled-in_scale",
    "pitted_surface"), which is right for the model and wrong for a report a
    quality engineer signs. Only the presentation changes — the id stays the key
    everywhere it is compared or stored.
    """
    if not name:
        return "—"
    return str(name).replace("_", " ").replace("-", " ").strip().capitalize()


templates.env.filters["datetime"] = format_datetime
templates.env.filters["time_ago"] = time_ago
templates.env.filters["percent"] = percent
templates.env.filters["verdict_class"] = verdict_class
templates.env.filters["defect_label"] = defect_label
templates.env.filters["filesize"] = filesize
templates.env.filters["severity_class"] = severity_class

def _asset_version() -> str:
    """Fingerprint the static assets so a redeploy busts the browser cache.

    Derived from the newest mtime under static/ rather than a hand-maintained
    version string, so it updates whenever CSS or JS actually changes and never
    goes stale by being forgotten.
    """
    static_dir = Path(__file__).resolve().parent / "static"
    try:
        newest = max(
            path.stat().st_mtime
            for path in static_dir.rglob("*")
            if path.is_file()
        )
    except ValueError:
        return "0"
    return str(int(newest))


def pending_review_count() -> int:
    """How many surfaces are waiting for a reviewer.

    Called from the navigation so a QA Manager sees their queue depth on every
    page. Opens its own short-lived session because the nav renders outside any
    particular route's dependency scope; it is a single indexed COUNT, and it
    returns 0 rather than raising if the table does not exist yet.
    """
    from sqlalchemy import func, select

    from web.database import SessionLocal
    from web.models import Inspection, Verdict

    try:
        with SessionLocal() as session:
            return (
                session.scalar(
                    select(func.count(Inspection.id))
                    .where(Inspection.review_verdict.is_(None))
                    .where(Inspection.verdict.in_([Verdict.REVIEW, Verdict.FAIL]))
                )
                or 0
            )
    except Exception:
        return 0


templates.env.globals["pending_review_count"] = pending_review_count
templates.env.globals["settings"] = settings
templates.env.globals["Role"] = Role
templates.env.globals["Verdict"] = Verdict
templates.env.globals["current_year"] = datetime.now(timezone.utc).year
# Called per render so edits appear on reload during development; the value is a
# cheap directory stat, not a file hash.
templates.env.globals["asset_version"] = _asset_version
