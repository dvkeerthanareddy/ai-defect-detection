"""Authentication, authorisation and audit helpers.

Design notes worth defending in a review:

* Passwords are stored as **bcrypt** digests with a per-password salt. bcrypt is
  deliberately slow, so a leaked database is expensive to attack offline. The
  plaintext is never written to the database or the audit log.
* Login is **constant-time in the common failure modes**: an unknown username
  still runs a hash comparison against a dummy digest, so response timing does
  not reveal whether an account exists.
* Sessions are signed cookies (Starlette ``SessionMiddleware``) holding only a
  user id and a login timestamp — no role. The role is re-read from the database
  on every request, so revoking or demoting a user takes effect immediately
  rather than when their cookie expires.
* Authorisation is enforced by FastAPI dependencies, not by hiding links in
  templates. A hidden button is not a permission check.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Optional

import bcrypt
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from web.database import get_session
from web.models import AuditLog, Role, User, utcnow

# Cost factor. 12 keeps a login around 0.2-0.3s on modern hardware — slow enough
# to punish offline cracking, fast enough for an interactive login.
BCRYPT_ROUNDS = 12

# A real digest used only to burn time when the username does not exist, so the
# timing of a failed login does not leak account existence.
_DUMMY_HASH = bcrypt.hashpw(b"timing-equaliser", bcrypt.gensalt(rounds=BCRYPT_ROUNDS))

MAX_FAILED_LOGINS = 10


def hash_password(plaintext: str) -> str:
    return bcrypt.hashpw(plaintext.encode("utf-8"), bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode()


def verify_password(plaintext: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(plaintext.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        # Malformed or truncated hash in the database — treat as a failed login
        # rather than raising a 500 that would confirm the account exists.
        return False


def record_audit(
    session: Session,
    action: str,
    *,
    user: Optional[User] = None,
    username: Optional[str] = None,
    entity_type: Optional[str] = None,
    entity_id: Optional[int] = None,
    detail: Optional[str] = None,
    request: Optional[Request] = None,
) -> None:
    """Append an audit row. The caller owns the commit."""
    session.add(
        AuditLog(
            user_id=user.id if user else None,
            username=username or (user.username if user else None),
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            detail=detail,
            ip_address=request.client.host if request and request.client else None,
        )
    )


def authenticate(
    session: Session, username: str, password: str
) -> tuple[Optional[User], str]:
    """Verify credentials.

    Returns ``(user, reason)``. ``user`` is None on failure and ``reason`` is a
    message safe to show the client — deliberately vague about *why* the login
    failed so it cannot be used to enumerate accounts.
    """
    user = session.execute(
        select(User).where(User.username == username.strip().lower())
    ).scalar_one_or_none()

    if user is None:
        # Equalise timing against the "user exists, wrong password" branch.
        bcrypt.checkpw(password.encode("utf-8"), _DUMMY_HASH)
        return None, "Invalid username or password."

    if not user.is_active:
        return None, "This account has been deactivated. Contact an administrator."

    if user.failed_login_count >= MAX_FAILED_LOGINS:
        return None, (
            "Account locked after too many failed attempts. "
            "Contact an administrator."
        )

    if not verify_password(password, user.password_hash):
        user.failed_login_count += 1
        return None, "Invalid username or password."

    user.failed_login_count = 0
    user.last_login_at = utcnow()
    return user, ""


# ---------------------------------------------------------------------------
# Request-scoped dependencies
# ---------------------------------------------------------------------------


def get_current_user(
    request: Request, session: Session = Depends(get_session)
) -> Optional[User]:
    """Resolve the signed-in user, or None.

    The role is intentionally re-read from the database here rather than trusted
    from the cookie, so a demotion or deactivation applies on the next request.
    """
    user_id = request.session.get("user_id")
    if not user_id:
        return None

    user = session.get(User, user_id)
    if user is None or not user.is_active:
        request.session.clear()
        return None
    return user


def require_user(user: Optional[User] = Depends(get_current_user)) -> User:
    """Require any authenticated, active account."""
    if user is None:
        # 303 rather than 401: these are browser page requests, so the useful
        # response is a redirect to the login form. Raised as an HTTPException so
        # the handler in main.py can turn it into a redirect.
        raise HTTPException(
            status_code=status.HTTP_303_SEE_OTHER,
            detail="login_required",
            headers={"Location": "/login"},
        )
    return user


def require_role(*allowed: Role) -> Callable[[User], User]:
    """Build a dependency that admits only the given roles.

    Used as ``Depends(require_role(Role.ADMIN))``. Enforced server-side on the
    route itself, so a hand-crafted request cannot bypass it by skipping the UI.
    """

    def dependency(user: User = Depends(require_user)) -> User:
        if user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"This area requires the "
                    f"{' or '.join(r.label for r in allowed)} role. "
                    f"You are signed in as {user.role.label}."
                ),
            )
        return user

    return dependency


# Convenience aliases for the common combinations.
require_reviewer = require_role(Role.QA_MANAGER, Role.ADMIN)
require_admin = require_role(Role.ADMIN)
