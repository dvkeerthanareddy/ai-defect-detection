"""Database models.

Four tables:

``users``        credentials, role and activation state
``batches``      a named group of inspections uploaded together
``inspections``  one inspected surface, its model output and its review state
``audit_log``    append-only record of security- and quality-relevant actions

The review columns on ``inspections`` are what make role separation meaningful:
an Operator records what the model said, and a QA Manager is the only role that
can confirm or overturn it. Both the original model verdict and the human
decision are kept, so an overturned call is still visible afterwards.
"""

from __future__ import annotations

import enum
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp.

    Stored as UTC everywhere; the templates format for display. Naive
    ``datetime.utcnow()`` is avoided because it silently loses the offset.
    """
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Role(str, enum.Enum):
    """Roles, ordered from least to most privileged.

    OPERATOR    — runs inspections, sees their own work
    QA_MANAGER  — sees all inspections, reviews and can overturn verdicts, reports
    ADMIN       — everything, plus user management and the audit log
    """

    OPERATOR = "operator"
    QA_MANAGER = "qa_manager"
    ADMIN = "admin"

    @property
    def label(self) -> str:
        return {
            Role.OPERATOR: "Operator",
            Role.QA_MANAGER: "QA Manager",
            Role.ADMIN: "Administrator",
        }[self]

    @property
    def description(self) -> str:
        return {
            Role.OPERATOR: "Runs inspections on the line and views their own history.",
            Role.QA_MANAGER: (
                "Reviews flagged surfaces, confirms or overturns model verdicts, "
                "and reads plant-wide reports."
            ),
            Role.ADMIN: "Manages users and roles, and reads the audit log.",
        }[self]


class Verdict(str, enum.Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW = "REVIEW"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True)
    full_name: Mapped[str] = mapped_column(String(255))
    # Only ever the bcrypt digest — the plaintext is never stored or logged.
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[Role] = mapped_column(Enum(Role), default=Role.OPERATOR)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Reset on success, incremented on failure — used to lock out brute force.
    failed_login_count: Mapped[int] = mapped_column(Integer, default=0)

    inspections: Mapped[List["Inspection"]] = relationship(
        back_populates="created_by", foreign_keys="Inspection.created_by_id"
    )

    @property
    def initials(self) -> str:
        parts = [p for p in self.full_name.split() if p]
        return "".join(p[0].upper() for p in parts[:2]) or self.username[:2].upper()

    def can_review(self) -> bool:
        return self.role in (Role.QA_MANAGER, Role.ADMIN)

    def can_view_all_inspections(self) -> bool:
        return self.role in (Role.QA_MANAGER, Role.ADMIN)

    def can_manage_users(self) -> bool:
        return self.role is Role.ADMIN

    def can_view_reports(self) -> bool:
        return self.role in (Role.QA_MANAGER, Role.ADMIN)


class Batch(Base):
    __tablename__ = "batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    reference: Mapped[str] = mapped_column(String(64), index=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"))

    created_by: Mapped["User"] = relationship(foreign_keys=[created_by_id])
    inspections: Mapped[List["Inspection"]] = relationship(back_populates="batch")


class Inspection(Base):
    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    # ---- source image -----------------------------------------------------
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255))
    annotated_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # ---- model output -----------------------------------------------------
    verdict: Mapped[Verdict] = mapped_column(Enum(Verdict))
    predicted_class: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # Which decision band the confidence fell into: high / medium / low.
    confidence_band: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    # Why this verdict was reached, in plain language. Persisted rather than
    # recomputed so the record still explains itself after the thresholds change.
    decision_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    severity: Mapped[str] = mapped_column(String(32), default="none")
    defect_area_fraction: Mapped[float] = mapped_column(Float, default=0.0)
    detection_count: Mapped[int] = mapped_column(Integer, default=0)
    # Boxes and per-class probabilities as JSON — schema-free by design so the
    # model can gain outputs without a migration.
    detections_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    probabilities_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Every defect type found on this surface, not just the strongest one. A rolled
    # plate routinely carries two or three at once, and a record naming only the top
    # class points the mill at the wrong process. JSON keyed by class name:
    # {"weld_line": {"regions": 2, "score": 0.99, "source": "both"}, ...}
    present_defects_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    created_by_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    batch_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("batches.id"), nullable=True
    )

    # ---- human review -----------------------------------------------------
    reviewed_by_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id"), nullable=True
    )
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    review_verdict: Mapped[Optional[Verdict]] = mapped_column(Enum(Verdict), nullable=True)
    review_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_by: Mapped["User"] = relationship(
        back_populates="inspections", foreign_keys=[created_by_id]
    )
    reviewed_by: Mapped[Optional["User"]] = relationship(foreign_keys=[reviewed_by_id])
    batch: Mapped[Optional["Batch"]] = relationship(back_populates="inspections")

    # ---- derived helpers --------------------------------------------------

    @property
    def detections(self) -> List[Dict[str, Any]]:
        return json.loads(self.detections_json) if self.detections_json else []

    @property
    def probabilities(self) -> Dict[str, float]:
        return json.loads(self.probabilities_json) if self.probabilities_json else {}

    @property
    def present_defects(self) -> Dict[str, Dict[str, Any]]:
        """Defect types found on the surface, strongest first.

        Falls back to the single predicted class for rows written before
        multi-defect reporting existed, so old inspections still render.
        """
        if self.present_defects_json:
            found = json.loads(self.present_defects_json)
            return dict(
                sorted(
                    found.items(),
                    key=lambda kv: float(kv[1].get("score") or 0.0),
                    reverse=True,
                )
            )
        if self.predicted_class:
            return {
                self.predicted_class: {
                    "regions": self.detection_count,
                    "score": self.confidence,
                    "source": "classifier",
                }
            }
        return {}

    @property
    def defect_type_count(self) -> int:
        return len(self.present_defects)

    @property
    def disposition(self) -> Dict[str, str]:
        """What should physically happen to this material.

        Derived on read rather than stored: it is a pure function of fields that
        are stored, so recomputing keeps it consistent if the rules are corrected,
        while the inputs behind any past decision remain in the record.
        """
        from web.knowledge import disposition as _disposition

        return _disposition(
            self.final_verdict.value,
            self.severity,
            list(self.present_defects),
            self.defect_area_fraction or 0.0,
        )

    @property
    def causes(self) -> List[Dict[str, str]]:
        """Probable upstream cause and owning team, one entry per defect found."""
        from web.knowledge import causes_for

        return causes_for(list(self.present_defects))

    @property
    def has_multiple_defect_types(self) -> bool:
        return self.defect_type_count > 1

    @property
    def is_reviewed(self) -> bool:
        return self.review_verdict is not None

    @property
    def final_verdict(self) -> Verdict:
        """The verdict that counts: a human decision supersedes the model's."""
        return self.review_verdict or self.verdict

    @property
    def was_overturned(self) -> bool:
        """True when a reviewer disagreed with the model."""
        return self.is_reviewed and self.review_verdict != self.verdict

    @property
    def needs_review(self) -> bool:
        return not self.is_reviewed and self.verdict in (Verdict.REVIEW, Verdict.FAIL)


class AuditLog(Base):
    """Append-only trail. Rows are never updated or deleted by the app."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )
    # Nullable so a failed login for an unknown username is still recorded.
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    username: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    action: Mapped[str] = mapped_column(String(64), index=True)
    entity_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    entity_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    user: Mapped[Optional["User"]] = relationship()
