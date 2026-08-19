"""Integration test: real images through the real models via the web app.

Unlike ``test_web_access.py`` (which never touches the models), this exercises the
whole path — HTTP upload, validation, inference, image persistence, database
record, review workflow and CSV export.

It is skipped automatically when the trained weights or the prepared dataset are
absent, so it does not fail on a clean checkout or in CI.

Run with:
    python -m pytest tests/test_web_inspection.py -v
or standalone:
    python tests/test_web_inspection.py
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="ferroscan-integration-")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP}/integration.db"
os.environ["SECRET_KEY"] = "integration-only-secret"
os.environ["APP_ENV"] = "development"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import select  # noqa: E402

from web.database import SessionLocal, init_database  # noqa: E402
from web.main import app  # noqa: E402
from web.models import Inspection, Role, User, Verdict  # noqa: E402
from web.security import hash_password  # noqa: E402

PASSWORD = "TestPass!2345"
CLASSIFIER = ROOT / "models" / "classifier.pt"
TEST_SPLIT = ROOT / "data" / "processed" / "test"

requires_models = pytest.mark.skipif(
    not CLASSIFIER.exists() or not TEST_SPLIT.exists(),
    reason="trained weights or prepared dataset not present",
)


def _sample(defect: str) -> Path:
    candidates = sorted((TEST_SPLIT / defect).glob("*.jpg"))
    if not candidates:
        pytest.skip(f"no test images for {defect}")
    return candidates[0]


# Prefixed so this module can share a process — and therefore the app's single
# settings object and database — with tests/test_web_access.py. Both modules set
# DATABASE_URL at import time, but web.config is only imported once, so whichever
# runs first owns the database and the second must not collide on unique columns.
OPERATOR = "insp_op"
REVIEWER = "insp_qa"


def setup_module(module=None):  # noqa: ANN001
    init_database()
    with SessionLocal() as session:
        for username, role in [(OPERATOR, Role.OPERATOR), (REVIEWER, Role.QA_MANAGER)]:
            # Checked per user rather than once, so a partially-seeded database
            # from a previous module is topped up instead of raising.
            if session.scalar(select(User).where(User.username == username)):
                continue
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


def _client(username: str) -> TestClient:
    client = TestClient(app, follow_redirects=False)
    response = client.post("/login", data={"username": username, "password": PASSWORD})
    assert response.status_code == 303
    return client


def _upload(client: TestClient, paths, **form):
    files = [("files", (p.name, p.read_bytes(), "image/jpeg")) for p in paths]
    data = {"confidence": "0.25", "batch_reference": "", "notes": ""}
    data.update(form)
    return client.post("/inspection/new", files=files, data=data)


@requires_models
def test_single_upload_classifies_correctly_and_persists():
    path = _sample("scratches")
    response = _upload(_client(OPERATOR), [path])

    assert response.status_code == 303
    location = response.headers["location"]
    assert location.startswith("/inspection/")
    inspection_id = int(location.rsplit("/", 1)[1])

    with SessionLocal() as session:
        item = session.get(Inspection, inspection_id)
        assert item is not None
        # The classifier has a multi-label head, so the labelled defect must be in
        # the set of defects reported as present. Asserting on predicted_class
        # (argmax) instead would fail on a surface carrying two real defects
        # whenever the second one scores marginally higher — a property of the
        # summary, not a misclassification.
        assert "scratches" in item.present_defects, (
            f"known-class image misclassified: found {list(item.present_defects)}"
        )
        assert item.confidence > 0.5
        assert item.verdict is Verdict.FAIL, "a defect image must not PASS"
        assert item.latency_ms and item.latency_ms > 0
        assert item.stored_filename, "the uploaded image must be persisted"
        # The stored name must not be the client-supplied one.
        assert item.stored_filename != path.name


@requires_models
def test_uploaded_images_are_served_only_to_permitted_users():
    response = _upload(_client(OPERATOR), [_sample("patches")])
    inspection_id = int(response.headers["location"].rsplit("/", 1)[1])

    owner = _client(OPERATOR)
    assert owner.get(f"/inspection/{inspection_id}/image").status_code == 200

    # Anonymous access must be refused — uploads are not on a public static mount.
    anonymous = TestClient(app, follow_redirects=False)
    assert anonymous.get(f"/inspection/{inspection_id}/image").status_code == 303


@requires_models
def test_batch_upload_groups_inspections():
    paths = [_sample(name) for name in ("scratches", "patches", "crazing")]
    response = _upload(_client(OPERATOR), paths, batch_reference="COIL-TEST-1")

    assert response.status_code == 303
    assert "/inspection/batch/" in response.headers["location"]
    batch_id = int(response.headers["location"].rsplit("/", 1)[1])

    with SessionLocal() as session:
        rows = list(
            session.scalars(select(Inspection).where(Inspection.batch_id == batch_id))
        )
        assert len(rows) == 3
        # Each upload must find its own labelled defect. Union rather than equality:
        # a surface may legitimately carry a second defect type as well.
        for item, expected in zip(
            sorted(rows, key=lambda r: r.id), ("scratches", "patches", "crazing")
        ):
            assert expected in item.present_defects, (
                f"{expected} not found; got {list(item.present_defects)}"
            )


@requires_models
def test_texture_defect_is_classified_but_may_not_localise():
    """Crazing covers the whole surface, so the detector often draws no box.

    That is expected behaviour, not a failure — but the verdict must still be
    FAIL and the severity must say 'unlocalised' rather than 'none', which would
    read as a clean surface.
    """
    response = _upload(_client(OPERATOR), [_sample("crazing")])
    inspection_id = int(response.headers["location"].rsplit("/", 1)[1])

    with SessionLocal() as session:
        item = session.get(Inspection, inspection_id)
        assert "crazing" in item.present_defects
        assert item.verdict is Verdict.FAIL
        if item.detection_count == 0:
            assert item.severity == "unlocalised"
            assert item.annotated_filename is None


@requires_models
def test_malformed_upload_is_rejected_cleanly():
    """A junk file must return 400, not a 500 and not a runtime pip install.

    Ultralytics patches PIL.Image.open so that any failure triggers
    ``check_requirements("pi-heif")``. web.services.inference deliberately calls
    the unpatched opener; this test is what keeps that bypass in place.
    """
    client = _client(OPERATOR)
    response = client.post(
        "/inspection/new",
        files={"files": ("payload.jpg", b"this is definitely not an image", "image/jpeg")},
        data={"confidence": "0.25"},
    )
    assert response.status_code == 400
    assert "not a readable image" in response.text


@requires_models
def test_non_image_document_is_rejected():
    """A document type is refused up front with a readable message."""
    client = _client(OPERATOR)
    response = client.post(
        "/inspection/new",
        files={"files": ("spec.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"confidence": "0.25"},
    )
    assert response.status_code == 400
    assert "is not an image file" in response.text


@requires_models
def test_any_decodable_image_format_is_accepted():
    """Upload support is decided by decoding, not by the file extension.

    A PNG, a WEBP and a BMP must all inspect successfully, and so must a real
    image carrying an extension the app has never heard of — because the operator
    on the line should not have to convert a file before inspecting it.
    """
    from io import BytesIO

    from PIL import Image

    source = Image.open(_sample("scratches")).convert("RGB")
    client = _client(OPERATOR)

    for filename, pil_format in [
        ("surface.png", "PNG"),
        ("surface.webp", "WEBP"),
        ("surface.bmp", "BMP"),
        ("surface.tiff", "TIFF"),
        ("surface.unknownext", "JPEG"),   # valid image, unfamiliar extension
    ]:
        buffer = BytesIO()
        source.save(buffer, format=pil_format)
        response = client.post(
            "/inspection/new",
            files={"files": (filename, buffer.getvalue(), "application/octet-stream")},
            data={"confidence": "0.25"},
        )
        assert response.status_code == 303, f"{filename} should be accepted"

        inspection_id = int(response.headers["location"].rsplit("/", 1)[1])
        with SessionLocal() as session:
            item = session.get(Inspection, inspection_id)
            # Same image, so the same defects must be found regardless of the
            # container format it arrived in — that is what this test is checking.
            assert "scratches" in item.present_defects, filename


@requires_models
def test_review_and_csv_export_round_trip():
    response = _upload(_client(OPERATOR), [_sample("inclusion")])
    inspection_id = int(response.headers["location"].rsplit("/", 1)[1])

    qa = _client(REVIEWER)
    review = qa.post(
        f"/inspection/{inspection_id}/review",
        data={"decision": "PASS", "notes": "surface acceptable on re-check"},
    )
    assert review.status_code == 303

    export = qa.get("/reports/export.csv")
    assert export.status_code == 200
    assert export.headers["content-type"].startswith("text/csv")

    lines = export.text.strip().splitlines()
    header = lines[0].split(",")
    assert "model_verdict" in header and "final_verdict" in header

    row = next(line for line in lines[1:] if line.startswith(f"{inspection_id},"))
    fields = row.split(",")

    # The model's own verdict is read from the record rather than asserted to be a
    # particular value: which band a given image lands in depends on the trained
    # weights, and this test is about the review round trip, not model confidence.
    with SessionLocal() as session:
        model_verdict = session.get(Inspection, inspection_id).verdict.value

    assert fields[header.index("model_verdict")] == model_verdict
    assert fields[header.index("final_verdict")] == "PASS"
    assert fields[header.index("overturned")] == (
        "yes" if model_verdict != "PASS" else "no"
    )
    assert fields[header.index("reviewed_by")] == REVIEWER


@requires_models
def test_every_defect_type_found_is_persisted_and_exported():
    """A surface can carry several defect types, and all of them must survive.

    This is the whole point of the sigmoid head: a record that keeps only the
    strongest class sends the mill after one cause when there were two. The test
    asserts the count is consistent end to end — model output, stored row, and CSV
    export — rather than asserting a specific number of defects, which depends on
    the trained weights.
    """
    response = _upload(_client(OPERATOR), [_sample("scratches")])
    inspection_id = int(response.headers["location"].rsplit("/", 1)[1])

    with SessionLocal() as session:
        item = session.get(Inspection, inspection_id)
        assert item.present_defects_json, "defect types were not persisted"
        found = item.present_defects
        assert found, "no defect types recorded for a defective surface"
        assert item.defect_type_count == len(found)
        assert item.has_multiple_defect_types == (len(found) > 1)
        # The exact key names are the contract between src.predict and the
        # templates. Jinja renders an unknown attribute as an empty string, so a
        # renamed key would silently blank the region counts on the detail page
        # instead of raising — assert the shape here where it does raise.
        for name, info in found.items():
            assert set(info) == {"score", "regions", "source"}, (name, sorted(info))
            assert info["source"] in {"detector", "classifier", "both"}, name
            assert isinstance(info["regions"], int)

    export = _client(REVIEWER).get("/reports/export.csv")
    assert export.status_code == 200
    lines = export.text.strip().splitlines()
    header = lines[0].split(",")
    assert "defect_types" in header and "defect_type_count" in header

    row = next(line for line in lines[1:] if line.startswith(f"{inspection_id},"))
    fields = next(csv.reader([row]))
    assert set(fields[header.index("defect_types")].split("|")) == set(found)
    assert fields[header.index("defect_type_count")] == str(len(found))


def test_legacy_rows_without_defect_types_still_render():
    """Rows written before multi-defect reporting must not break the detail page.

    The column was added to an existing database, so every historical inspection
    has it NULL. Falling back to the single predicted class keeps those records
    readable instead of showing a defective surface as having no defects.
    """
    legacy = Inspection(
        original_filename="legacy.jpg",
        stored_filename="legacy.jpg",
        verdict=Verdict.FAIL,
        predicted_class="scratches",
        confidence=0.91,
        severity="moderate",
        detection_count=2,
        present_defects_json=None,
        created_by_id=1,
    )
    assert list(legacy.present_defects) == ["scratches"]
    assert legacy.defect_type_count == 1
    assert legacy.has_multiple_defect_types is False
    assert legacy.present_defects["scratches"]["regions"] == 2

    # And a row with neither must degrade to empty, not raise.
    blank = Inspection(
        original_filename="blank.jpg",
        stored_filename="blank.jpg",
        verdict=Verdict.PASS,
        predicted_class=None,
        created_by_id=1,
    )
    assert blank.present_defects == {}
    assert blank.defect_type_count == 0


def _run_standalone() -> int:
    import traceback

    if not CLASSIFIER.exists() or not TEST_SPLIT.exists():
        print("SKIPPED — trained weights or prepared dataset not present.")
        return 0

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
