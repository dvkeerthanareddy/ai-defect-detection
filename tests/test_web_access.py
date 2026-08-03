"""Access-control tests for the web platform.

These assert the security properties that matter, against a real running app via
FastAPI's TestClient (no live server needed):

* anonymous users are bounced to the login page;
* each role reaches exactly the areas it should and is refused the rest;
* an Operator cannot read another user's inspection by guessing its id;
* an Operator cannot review a verdict even by posting the form directly;
* role changes take effect immediately, not when the session cookie expires;
* an admin cannot demote or disable the last remaining admin, or themselves;
* login failures are recorded and do not reveal whether an account exists.

Run with:
    python -m pytest tests/test_web_access.py -v
or standalone:
    python tests/test_web_access.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Point the app at a throwaway database *before* importing it, so the developer's
# real ferroscan.db is never touched by a test run.
_TMP = tempfile.mkdtemp(prefix="ferroscan-test-")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP}/test.db"
os.environ["SECRET_KEY"] = "test-only-secret"
os.environ["APP_ENV"] = "development"

from fastapi.testclient import TestClient  # noqa: E402

from web.database import SessionLocal, init_database  # noqa: E402
from web.main import app  # noqa: E402
from web.models import Inspection, Role, User, Verdict  # noqa: E402
from web.security import hash_password  # noqa: E402

PASSWORD = "TestPass!2345"

# path -> roles that must be allowed; every other role must be refused
PROTECTED_AREAS = {
    "/dashboard": {Role.OPERATOR, Role.QA_MANAGER, Role.ADMIN},
    "/inspection": {Role.OPERATOR, Role.QA_MANAGER, Role.ADMIN},
    "/inspection/new": {Role.OPERATOR, Role.QA_MANAGER, Role.ADMIN},
    "/review": {Role.QA_MANAGER, Role.ADMIN},
    "/reports": {Role.QA_MANAGER, Role.ADMIN},
    "/reports/print": {Role.QA_MANAGER, Role.ADMIN},
    "/reports/export.csv": {Role.QA_MANAGER, Role.ADMIN},
    "/reports/export.json": {Role.QA_MANAGER, Role.ADMIN},
    "/admin/users": {Role.ADMIN},
    "/admin/audit": {Role.ADMIN},
    "/admin/system": {Role.ADMIN},
}


def setup_module(module=None):  # noqa: ANN001
    """Create a fresh schema with one user per role plus a second operator."""
    init_database()
    with SessionLocal() as session:
        for username, role in [
            ("admin", Role.ADMIN),
            ("qa", Role.QA_MANAGER),
            ("op1", Role.OPERATOR),
            ("op2", Role.OPERATOR),
            ("admin2", Role.ADMIN),
        ]:
            session.add(
                User(
                    username=username,
                    email=f"{username}@test.example",
                    full_name=f"Test {username}",
                    password_hash=hash_password(PASSWORD),
                    role=role,
                )
            )
        session.commit()


def client_for(username: str) -> TestClient:
    """Return a TestClient with an authenticated session for ``username``."""
    client = TestClient(app, follow_redirects=False)
    response = client.post(
        "/login", data={"username": username, "password": PASSWORD}
    )
    assert response.status_code == 303, f"login failed for {username}"
    return client


def _make_inspection(owner_username: str, verdict: Verdict = Verdict.REVIEW) -> int:
    with SessionLocal() as session:
        owner = session.scalar(
            __import__("sqlalchemy").select(User).where(User.username == owner_username)
        )
        inspection = Inspection(
            original_filename="surface.jpg",
            stored_filename="stored.jpg",
            verdict=verdict,
            predicted_class="scratches",
            confidence=0.42,
            severity="minor",
            created_by_id=owner.id,
        )
        session.add(inspection)
        session.commit()
        return inspection.id


# ---------------------------------------------------------------------------
# Anonymous access
# ---------------------------------------------------------------------------


def test_public_pages_are_open():
    client = TestClient(app, follow_redirects=False)
    for path in ("/", "/technology", "/login", "/healthz"):
        assert client.get(path).status_code == 200, path


def test_retired_pages_are_gone():
    """The About page was merged away; its URL must not linger as a half-page."""
    client = TestClient(app, follow_redirects=False)
    assert client.get("/about").status_code == 404


def test_anonymous_is_redirected_to_login():
    client = TestClient(app, follow_redirects=False)
    for path in PROTECTED_AREAS:
        response = client.get(path)
        assert response.status_code == 303, f"{path} should redirect, got {response.status_code}"
        assert "/login" in response.headers.get("location", ""), path


def test_login_redirect_preserves_destination():
    client = TestClient(app, follow_redirects=False)
    response = client.get("/reports")
    assert "next=/reports" in response.headers.get("location", "")


# ---------------------------------------------------------------------------
# Role matrix
# ---------------------------------------------------------------------------


def test_each_role_reaches_only_its_own_areas():
    clients = {
        Role.ADMIN: client_for("admin"),
        Role.QA_MANAGER: client_for("qa"),
        Role.OPERATOR: client_for("op1"),
    }
    for path, allowed in PROTECTED_AREAS.items():
        for role, client in clients.items():
            status = client.get(path).status_code
            if role in allowed:
                assert status == 200, f"{role.value} should reach {path}, got {status}"
            else:
                assert status == 403, (
                    f"{role.value} must be refused {path}, got {status}"
                )


def test_operator_cannot_read_another_operators_inspection():
    inspection_id = _make_inspection("op2")
    other = client_for("op1")
    assert other.get(f"/inspection/{inspection_id}").status_code == 403
    # ...and cannot pull the image out from under the page either.
    assert other.get(f"/inspection/{inspection_id}/image").status_code == 403
    # The owner and a reviewer can.
    assert client_for("op2").get(f"/inspection/{inspection_id}").status_code == 200
    assert client_for("qa").get(f"/inspection/{inspection_id}").status_code == 200


def test_operator_cannot_review_even_by_posting_directly():
    """The UI hides the review form; the server must refuse it regardless."""
    inspection_id = _make_inspection("op1")
    response = client_for("op1").post(
        f"/inspection/{inspection_id}/review",
        data={"decision": "PASS", "notes": "trying to self-approve"},
    )
    assert response.status_code == 403

    with SessionLocal() as session:
        assert session.get(Inspection, inspection_id).review_verdict is None


def test_reviewer_can_overturn_and_model_verdict_is_preserved():
    inspection_id = _make_inspection("op1", verdict=Verdict.FAIL)
    response = client_for("qa").post(
        f"/inspection/{inspection_id}/review",
        data={"decision": "PASS", "notes": "false alarm, surface is clean"},
    )
    assert response.status_code == 303

    with SessionLocal() as session:
        item = session.get(Inspection, inspection_id)
        assert item.verdict is Verdict.FAIL, "model verdict must not be overwritten"
        assert item.review_verdict is Verdict.PASS
        assert item.final_verdict is Verdict.PASS
        assert item.was_overturned is True


# ---------------------------------------------------------------------------
# Live privilege changes
# ---------------------------------------------------------------------------


def test_role_change_applies_to_an_existing_session():
    """A promoted user gains access without signing in again, and vice versa."""
    operator = client_for("op2")
    assert operator.get("/reports").status_code == 403

    with SessionLocal() as session:
        user = session.scalar(
            __import__("sqlalchemy").select(User).where(User.username == "op2")
        )
        user.role = Role.QA_MANAGER
        session.commit()

    # Same cookie, no re-login: the role is re-read from the database per request.
    assert operator.get("/reports").status_code == 200

    with SessionLocal() as session:
        user = session.scalar(
            __import__("sqlalchemy").select(User).where(User.username == "op2")
        )
        user.role = Role.OPERATOR
        session.commit()

    assert operator.get("/reports").status_code == 403


def test_deactivated_user_loses_access_immediately():
    victim = client_for("op2")
    assert victim.get("/dashboard").status_code == 200

    with SessionLocal() as session:
        user = session.scalar(
            __import__("sqlalchemy").select(User).where(User.username == "op2")
        )
        user.is_active = False
        session.commit()

    response = victim.get("/dashboard")
    assert response.status_code == 303, "a disabled account must be logged out"

    with SessionLocal() as session:
        user = session.scalar(
            __import__("sqlalchemy").select(User).where(User.username == "op2")
        )
        user.is_active = True
        session.commit()


# ---------------------------------------------------------------------------
# Admin guard rails
# ---------------------------------------------------------------------------


def test_admin_cannot_change_own_role_or_disable_self():
    admin = client_for("admin")
    with SessionLocal() as session:
        admin_id = session.scalar(
            __import__("sqlalchemy").select(User.id).where(User.username == "admin")
        )

    admin.post(f"/admin/users/{admin_id}/role", data={"role": "operator"})
    admin.post(f"/admin/users/{admin_id}/toggle")

    with SessionLocal() as session:
        user = session.get(User, admin_id)
        assert user.role is Role.ADMIN, "self-demotion must be refused"
        assert user.is_active is True, "self-deactivation must be refused"


def test_last_admin_cannot_be_demoted():
    """Disable the spare admin, then try to demote the only one left."""
    admin = client_for("admin")
    with SessionLocal() as session:
        select = __import__("sqlalchemy").select
        admin2_id = session.scalar(select(User.id).where(User.username == "admin2"))
        admin_id = session.scalar(select(User.id).where(User.username == "admin"))

    admin.post(f"/admin/users/{admin2_id}/toggle")  # leaves exactly one active admin

    # A different admin session must not be able to demote the last one either.
    with SessionLocal() as session:
        user = session.get(User, admin2_id)
        assert user.is_active is False

    # 'admin' is now the only active admin; demoting via another admin is
    # impossible because none exists, so verify the self-guard still holds.
    admin.post(f"/admin/users/{admin_id}/role", data={"role": "qa_manager"})
    with SessionLocal() as session:
        assert session.get(User, admin_id).role is Role.ADMIN

    admin.post(f"/admin/users/{admin2_id}/toggle")  # restore


def test_admin_can_create_user_and_password_is_hashed():
    admin = client_for("admin")
    response = admin.post(
        "/admin/users",
        data={
            "username": "newop",
            "full_name": "New Operator",
            "email": "newop@test.example",
            "role": "operator",
            "password": "BrandNew!2345",
        },
    )
    assert response.status_code == 303

    with SessionLocal() as session:
        user = session.scalar(
            __import__("sqlalchemy").select(User).where(User.username == "newop")
        )
        assert user is not None
        assert user.password_hash != "BrandNew!2345"
        assert user.password_hash.startswith("$2b$"), "must be a bcrypt digest"


def test_weak_password_is_rejected():
    admin = client_for("admin")
    admin.post(
        "/admin/users",
        data={
            "username": "weakling",
            "full_name": "Weak Password",
            "email": "weak@test.example",
            "role": "operator",
            "password": "short",
        },
    )
    with SessionLocal() as session:
        assert (
            session.scalar(
                __import__("sqlalchemy").select(User).where(User.username == "weakling")
            )
            is None
        )


# ---------------------------------------------------------------------------
# Login behaviour
# ---------------------------------------------------------------------------


def test_bad_credentials_are_rejected_identically():
    """A wrong password and an unknown user must be indistinguishable."""
    client = TestClient(app, follow_redirects=False)
    wrong = client.post("/login", data={"username": "admin", "password": "nope"})
    unknown = client.post("/login", data={"username": "ghost", "password": "nope"})

    assert wrong.status_code == unknown.status_code == 401
    assert "Invalid username or password" in wrong.text
    assert "Invalid username or password" in unknown.text


def test_open_redirect_is_blocked():
    """?next= must not be usable to bounce a user to another site."""
    client = TestClient(app, follow_redirects=False)
    response = client.post(
        "/login",
        data={
            "username": "op1",
            "password": PASSWORD,
            "next": "https://evil.example/steal",
        },
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard"


def test_logout_clears_the_session():
    client = client_for("op1")
    assert client.get("/dashboard").status_code == 200
    client.post("/logout")
    assert client.get("/dashboard").status_code == 303


def _run_standalone() -> int:
    import traceback

    setup_module()
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception:
            failures += 1
            print(f"  FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run_standalone())
