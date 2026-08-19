"""Unit tests for the pieces of the pipeline where a silent bug would be costly.

Run with:
    python -m pytest tests/ -v
or without pytest installed:
    python tests/test_pipeline.py
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prepare_data import (
    build_class_lookup,
    classify_image,
    group_duplicates,
    stratified_split,
)
from src.predict import Detection, decide_verdict, severity_from_area
from src.prepare_yolo import voc_to_yolo

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


# ---------------------------------------------------------------------------
# Class inference from file paths
# ---------------------------------------------------------------------------


def test_class_from_parent_folder():
    lookup = build_class_lookup(CLASSES)
    path = Path("data/raw/NEU-DET/train/images/scratches/scratches_12.jpg")
    assert classify_image(path, lookup) == "scratches"


def test_class_from_filename_when_layout_is_flat():
    lookup = build_class_lookup(CLASSES)
    path = Path("data/raw/NEU-DET/IMAGES/rolled-in_scale_7.jpg")
    assert classify_image(path, lookup) == "rolled-in_scale"


def test_class_matching_is_separator_and_case_insensitive():
    """'Rolled-In_Scale' and 'rolled_in_scale' must map to the same class."""
    lookup = build_class_lookup(CLASSES)
    for folder in ("Rolled-In_Scale", "rolled_in_scale", "ROLLEDINSCALE"):
        path = Path(f"data/raw/{folder}/img_1.jpg")
        assert classify_image(path, lookup) == "rolled-in_scale", folder


def test_longest_class_prefix_wins():
    """A file named pitted_surface_1.jpg must not match a shorter class first."""
    lookup = build_class_lookup(CLASSES + ["pitted"])
    path = Path("flat/pitted_surface_1.jpg")
    assert classify_image(path, lookup) == "pitted_surface"


def test_unknown_class_returns_none():
    lookup = build_class_lookup(CLASSES)
    assert classify_image(Path("data/raw/other/photo.jpg"), lookup) is None


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def test_split_is_per_class_and_covers_every_image():
    grouped = {name: [Path(f"{name}/{i}.jpg") for i in range(100)] for name in CLASSES}
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    assignment, _ = stratified_split(grouped, ratios, seed=42)

    assert len(assignment) == 600, "every image must be assigned exactly once"

    for name in CLASSES:
        splits = [assignment[Path(f"{name}/{i}.jpg")] for i in range(100)]
        assert splits.count("train") == 70
        assert splits.count("val") == 15
        assert splits.count("test") == 15


def test_split_is_deterministic_for_a_fixed_seed():
    grouped = {"scratches": [Path(f"s/{i}.jpg") for i in range(50)]}
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    first, _ = stratified_split(grouped, ratios, seed=7)
    second, _ = stratified_split(grouped, ratios, seed=7)
    assert first == second


def test_rounding_remainder_is_not_dropped():
    """7 images with 70/15/15 must still place all 7 somewhere."""
    grouped = {"crazing": [Path(f"c/{i}.jpg") for i in range(7)]}
    assignment, _ = stratified_split(
        grouped, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1
    )
    assert len(assignment) == 7


# ---------------------------------------------------------------------------
# Duplicate grouping — the guard against train/test leakage
# ---------------------------------------------------------------------------


def _write_image(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A 2-D uint8 array is inferred as mode "L"; passing mode= is deprecated.
    Image.fromarray(array.astype(np.uint8)).save(path)
    return path


def test_identical_images_are_grouped(tmp_path=None):
    tmp = Path(tmp_path) if tmp_path else Path("/tmp/neu_test_group")
    tmp.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    texture = rng.integers(0, 255, size=(64, 64))

    a = _write_image(tmp / "dup_a.jpg", texture)
    b = _write_image(tmp / "dup_b.jpg", texture)          # identical copy
    c = _write_image(tmp / "other.jpg", rng.integers(0, 255, size=(64, 64)))

    clusters = group_duplicates([a, b, c], threshold=4)
    sizes = sorted(len(cluster) for cluster in clusters)
    assert sizes == [1, 2], f"expected one pair and one single, got {sizes}"

    pair = next(cluster for cluster in clusters if len(cluster) == 2)
    assert {p.name for p in pair} == {"dup_a.jpg", "dup_b.jpg"}


def test_grouped_duplicates_never_span_splits(tmp_path=None):
    """The whole point of grouping: a duplicated surface stays in one split."""
    tmp = Path(tmp_path) if tmp_path else Path("/tmp/neu_test_nospan")
    tmp.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1)
    paths = []
    # 20 distinct images ...
    for i in range(20):
        paths.append(_write_image(tmp / f"img_{i}.jpg", rng.integers(0, 255, (64, 64))))
    # ... plus 4 exact copies of image 0, which must not be scattered.
    duplicate_source = np.asarray(Image.open(paths[0]).convert("L"))
    for i in range(4):
        paths.append(_write_image(tmp / f"copy_{i}.jpg", duplicate_source))

    assignment, duplicate_counts = stratified_split(
        {"scratches": paths},
        {"train": 0.7, "val": 0.15, "test": 0.15},
        seed=3,
        group_near_duplicates=True,
        ahash_threshold=4,
    )

    assert duplicate_counts["scratches"] == 1, "the 5 copies form exactly one cluster"

    copy_splits = {
        assignment[p] for p in paths if p.name.startswith("copy_") or p.name == "img_0.jpg"
    }
    assert len(copy_splits) == 1, f"duplicate cluster was split across {copy_splits}"
    assert len(assignment) == len(paths), "every image still assigned"


def test_transitive_duplicates_end_up_in_one_cluster(tmp_path=None):
    """If A~B and B~C but A and C are further apart, all three must group."""
    tmp = Path(tmp_path) if tmp_path else Path("/tmp/neu_test_transitive")
    tmp.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2)
    base = rng.integers(0, 255, size=(64, 64)).astype(np.int16)

    a = _write_image(tmp / "a.jpg", base)
    # Nudge a growing patch of pixels across the mean to move a few hash bits.
    nudged_b = base.copy()
    nudged_b[:8, :8] = 255 - nudged_b[:8, :8]
    b = _write_image(tmp / "b.jpg", nudged_b)
    nudged_c = nudged_b.copy()
    nudged_c[8:16, 8:16] = 255 - nudged_c[8:16, 8:16]
    c = _write_image(tmp / "c.jpg", nudged_c)

    # A generous threshold guarantees the chain a-b-c links transitively.
    clusters = group_duplicates([a, b, c], threshold=40)
    assert len(clusters) == 1, f"expected one transitive cluster, got {len(clusters)}"
    assert len(clusters[0]) == 3


def test_unreadable_image_does_not_crash_grouping(tmp_path=None):
    tmp = Path(tmp_path) if tmp_path else Path("/tmp/neu_test_broken")
    tmp.mkdir(parents=True, exist_ok=True)

    good = _write_image(tmp / "good.jpg", np.zeros((32, 32)))
    broken = tmp / "broken.jpg"
    broken.write_text("this is not an image", encoding="utf-8")

    clusters = group_duplicates([good, broken], threshold=4)
    # The broken file must still be assigned somewhere rather than vanish.
    assert sum(len(cluster) for cluster in clusters) == 2


# ---------------------------------------------------------------------------
# VOC -> YOLO conversion
# ---------------------------------------------------------------------------


def _write_voc(path: Path, width: int, height: int, objects) -> None:
    annotation = ET.Element("annotation")
    size = ET.SubElement(annotation, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    for name, (xmin, ymin, xmax, ymax) in objects:
        obj = ET.SubElement(annotation, "object")
        ET.SubElement(obj, "name").text = name
        box = ET.SubElement(obj, "bndbox")
        for tag, value in (
            ("xmin", xmin),
            ("ymin", ymin),
            ("xmax", xmax),
            ("ymax", ymax),
        ):
            ET.SubElement(box, tag).text = str(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(annotation).write(path)


def test_voc_box_converts_to_normalised_yolo_centre_format(tmp_path=None):
    tmp = Path(tmp_path) if tmp_path else Path("/tmp/neu_test_voc")
    tmp.mkdir(parents=True, exist_ok=True)

    image_path = tmp / "scratches_1.jpg"
    Image.fromarray(np.zeros((200, 200), dtype=np.uint8)).save(image_path)
    xml_path = tmp / "scratches_1.xml"
    # A 100x50 box centred at (100, 75) in a 200x200 image.
    _write_voc(xml_path, 200, 200, [("scratches", (50, 50, 150, 100))])

    lookup = {name.replace("-", "").replace("_", ""): i for i, name in enumerate(CLASSES)}
    lines, problems = voc_to_yolo(xml_path, image_path, lookup)

    assert len(lines) == 1, problems
    class_id, cx, cy, bw, bh = lines[0].split()
    assert int(class_id) == 5  # scratches
    assert abs(float(cx) - 0.5) < 1e-6      # (50+150)/2 / 200
    assert abs(float(cy) - 0.375) < 1e-6    # (50+100)/2 / 200
    assert abs(float(bw) - 0.5) < 1e-6      # 100/200
    assert abs(float(bh) - 0.25) < 1e-6     # 50/200


def test_out_of_bounds_box_is_clamped_not_dropped(tmp_path=None):
    tmp = Path(tmp_path) if tmp_path else Path("/tmp/neu_test_clamp")
    tmp.mkdir(parents=True, exist_ok=True)

    image_path = tmp / "crazing_1.jpg"
    Image.fromarray(np.zeros((200, 200), dtype=np.uint8)).save(image_path)
    xml_path = tmp / "crazing_1.xml"
    # xmax exceeds the image width — must be clamped to 200, giving cx < 1.0.
    _write_voc(xml_path, 200, 200, [("crazing", (100, 100, 260, 190))])

    lookup = {name.replace("-", "").replace("_", ""): i for i, name in enumerate(CLASSES)}
    lines, _ = voc_to_yolo(xml_path, image_path, lookup)

    assert len(lines) == 1
    _, cx, _, bw, _ = lines[0].split()
    assert float(cx) <= 1.0 and float(bw) <= 1.0
    assert abs(float(cx) - 0.75) < 1e-6   # (100+200)/2 / 200


def test_degenerate_and_unknown_objects_are_reported(tmp_path=None):
    tmp = Path(tmp_path) if tmp_path else Path("/tmp/neu_test_bad")
    tmp.mkdir(parents=True, exist_ok=True)

    image_path = tmp / "inclusion_1.jpg"
    Image.fromarray(np.zeros((200, 200), dtype=np.uint8)).save(image_path)
    xml_path = tmp / "inclusion_1.xml"
    _write_voc(
        xml_path,
        200,
        200,
        [
            ("inclusion", (10, 10, 10, 10)),   # zero area
            ("not_a_defect", (20, 20, 60, 60)),  # unknown class
        ],
    )

    lookup = {name.replace("-", "").replace("_", ""): i for i, name in enumerate(CLASSES)}
    lines, problems = voc_to_yolo(xml_path, image_path, lookup)

    assert lines == []
    assert problems["degenerate_box"] == 1
    assert any(key.startswith("unknown_class") for key in problems)


def test_image_dimensions_override_stale_xml_size(tmp_path=None):
    """A wrong <size> in the XML must not skew the normalisation."""
    tmp = Path(tmp_path) if tmp_path else Path("/tmp/neu_test_size")
    tmp.mkdir(parents=True, exist_ok=True)

    image_path = tmp / "patches_1.jpg"
    Image.fromarray(np.zeros((100, 100), dtype=np.uint8)).save(image_path)
    xml_path = tmp / "patches_1.xml"
    # XML claims 400x400 but the real image is 100x100.
    _write_voc(xml_path, 400, 400, [("patches", (0, 0, 50, 50))])

    lookup = {name.replace("-", "").replace("_", ""): i for i, name in enumerate(CLASSES)}
    lines, _ = voc_to_yolo(xml_path, image_path, lookup)

    _, cx, cy, bw, bh = lines[0].split()
    # Normalised against the true 100px image: 50/100 = 0.5, not 50/400 = 0.125.
    assert abs(float(bw) - 0.5) < 1e-6
    assert abs(float(bh) - 0.5) < 1e-6


# ---------------------------------------------------------------------------
# Inspection decision logic
# ---------------------------------------------------------------------------


def test_severity_bands():
    assert severity_from_area(0.0, 0) == "none"
    assert severity_from_area(0.01, 1) == "minor"
    assert severity_from_area(0.06, 1) == "major"      # area crosses 5%
    assert severity_from_area(0.01, 3) == "major"       # count crosses 3
    assert severity_from_area(0.20, 1) == "critical"    # area crosses 15%
    assert severity_from_area(0.01, 5) == "critical"    # count crosses 5


def test_severity_is_none_only_when_no_defects():
    """A large area with zero boxes is still 'none' — area comes from boxes."""
    assert severity_from_area(0.9, 0) == "none"


def test_detection_area():
    detection = Detection(label="scratches", confidence=0.9, box=(10, 20, 60, 100))
    assert detection.area == 50 * 80


def test_detection_area_is_zero_for_inverted_box():
    detection = Detection(label="crazing", confidence=0.5, box=(60, 100, 10, 20))
    assert detection.area == 0.0


# ---------------------------------------------------------------------------
# Three-band verdict mapping
# ---------------------------------------------------------------------------

BANDS = {"high_confidence": 0.85, "review_confidence": 0.60}


def test_high_confidence_defect_fails():
    verdict, reason = decide_verdict("scratches", 0.97, 0, **BANDS)
    assert verdict == "FAIL"
    assert "0.97" in reason


def test_medium_confidence_goes_to_review():
    verdict, reason = decide_verdict("scratches", 0.72, 0, **BANDS)
    assert verdict == "REVIEW"
    assert "review band" in reason


def test_low_confidence_goes_to_review_not_fail():
    """The critical direction check.

    A near-random prediction means "unknown", not "defective". Mapping low
    confidence to FAIL would auto-reject every surface the model cannot read,
    which is the opposite of what a human-in-the-loop system is for.
    """
    verdict, reason = decide_verdict("scratches", 0.21, 0, **BANDS)
    assert verdict == "REVIEW", "low confidence must escalate, never auto-reject"
    assert "too low to act on" in reason


def test_reason_names_every_defect_found_not_just_the_strongest():
    """The stored explanation must match the stored record.

    The verdict is driven by the strongest score, but a plate carrying two defects
    logged as "classified as inclusion" sends the mill after one cause when there
    were two — and that sentence is what a reviewer reads months later.
    """
    verdict, reason = decide_verdict(
        "inclusion", 0.99, 0, present_defects=["inclusion", "scratches"], **BANDS
    )
    assert verdict == "FAIL"
    assert "inclusion and scratches" in reason
    assert "2 defect types" in reason

    # A single defect must not gain the plural phrasing.
    _, single = decide_verdict(
        "inclusion", 0.99, 0, present_defects=["inclusion"], **BANDS
    )
    assert "inclusion with 0.99 confidence" in single
    assert "defect types" not in single

    # Omitting the argument entirely must behave as before, so existing callers
    # and stored rows keep their wording.
    _, legacy = decide_verdict("inclusion", 0.99, 0, **BANDS)
    assert legacy == single


def test_clean_and_defective_at_once_goes_to_review():
    """A sigmoid head can score one surface as both clean and cracked.

    The scores are independent, so this contradiction is reachable — and resolving
    it by believing the larger number would release defective material whenever
    "defect-free" happened to edge ahead. It must escalate instead.
    """
    verdict, reason = decide_verdict(
        "defect_free", 0.91, 0,
        defect_free_class="defect_free",
        present_defects=["crack"],
        clean_score=0.91,
        **BANDS,
    )
    assert verdict == "REVIEW", "a contradiction must never auto-dispose material"
    assert "cannot both be true" in reason

    # A genuinely clean surface still passes.
    verdict, _ = decide_verdict(
        "defect_free", 0.97, 0,
        defect_free_class="defect_free",
        present_defects=[],
        clean_score=0.97,
        **BANDS,
    )
    assert verdict == "PASS"

    # A confident defect with a negligible clean score takes the normal path.
    verdict, _ = decide_verdict(
        "crack", 0.93, 0,
        defect_free_class="defect_free",
        present_defects=["crack"],
        clean_score=0.02,
        **BANDS,
    )
    assert verdict == "FAIL"


def test_defect_free_is_never_reported_as_a_defect():
    """The clean class must not leak into the list of defects found.

    It is a class the model predicts, but counting it as a defect would put it in
    the plant's defect distribution and route "defect_free" to a process owner.
    """
    from src.predict import collect_present_defects

    found = collect_present_defects(
        {"defect_free": 0.96, "crack": 0.10},
        [],
        multi_label=True,
        present_threshold=0.5,
        defect_free_class="defect_free",
    )
    assert found == {}, f"clean class leaked into defects: {found}"


def test_every_class_has_documentation_and_process_knowledge():
    """Adding a class to the taxonomy must not silently skip the human-facing half.

    A new class with no catalogue entry vanishes from the public defect list, and
    one with no process knowledge produces an inspection that names a defect but
    cannot say what causes it or who owns it — the exact gap this product exists to
    close. Both failures are invisible at runtime, so they are caught here.
    """
    from src.config import load_config
    from web.knowledge import PROCESS_KNOWLEDGE
    from web.routers.public import DEFECT_CATALOGUE

    classes = set(load_config().classes)
    defects = classes - {"defect_free"}

    catalogued = {entry["slug"] for entry in DEFECT_CATALOGUE}
    assert defects - catalogued == set(), (
        f"defect classes missing a public catalogue entry: {sorted(defects - catalogued)}"
    )
    assert catalogued - defects == set(), (
        f"catalogue lists classes the model cannot predict: {sorted(catalogued - defects)}"
    )

    # Every class, including defect_free, needs an entry: the detail page reads it
    # for the clean case too.
    missing = classes - set(PROCESS_KNOWLEDGE)
    assert missing == set(), f"classes with no process knowledge: {sorted(missing)}"

    for slug, entry in PROCESS_KNOWLEDGE.items():
        for field in ("cause", "owner", "action"):
            assert entry.get(field), f"{slug} has no {field}"


def test_certified_clean_surface_is_released_not_held():
    """Regression: a clean surface was being held for review.

    Severity is marked "unlocalised" when a surface is confidently classified but
    the detector drew no box — written for texture defects like crazing, where the
    missing box is a genuine gap in the evidence. Once a defect-free class existed
    the same rule fired on clean surfaces, where no box is the *correct* outcome,
    and the disposition layer then refused to release perfectly good material.
    """
    from web.knowledge import disposition

    # The clean path: no defects, nothing localised, severity none.
    assert disposition("PASS", "none", [], 0.0)["key"] == "release"

    # The rule it must not break: a confidently classified defect with no box is
    # still a defect, and must never be released.
    held = disposition("FAIL", "unlocalised", ["crazing"], 0.0)
    assert held["key"] == "scrap"

    # And a surface marked unlocalised with no identified defect stays held —
    # that combination means the evidence is genuinely incomplete.
    assert disposition("FAIL", "unlocalised", [], 0.0)["key"] == "hold"


def test_disposition_separates_structural_from_cosmetic():
    """A verdict is not a decision — these four outcomes have very different costs."""
    from web.knowledge import disposition

    # Structural, however small: cannot be downgraded and sold.
    assert disposition("FAIL", "minor", ["crazing"], 0.01)["key"] == "scrap"
    # Cosmetic and light: sell at a lower surface grade.
    assert disposition("FAIL", "minor", ["water_spot"], 0.02)["key"] == "downgrade"
    # Cosmetic but extensive: reprocessing beats losing the grade.
    assert disposition("FAIL", "major", ["water_spot"], 0.30)["key"] == "rework"
    # Unsettled: never dispose of material automatically.
    assert disposition("REVIEW", "minor", ["silk_spot"], 0.01)["key"] == "hold"
    # Clean.
    assert disposition("PASS", "none", [], 0.0)["key"] == "release"
    # One structural defect among cosmetic ones still forces scrap.
    assert disposition("FAIL", "minor", ["water_spot", "inclusion"], 0.02)["key"] == "scrap"


def test_localised_region_fails_regardless_of_classifier_confidence():
    """A drawn box is direct evidence, so it outranks a hesitant classifier."""
    verdict, reason = decide_verdict("patches", 0.33, 2, **BANDS)
    assert verdict == "FAIL"
    assert "2 defect region" in reason


def test_pass_requires_evidence_of_absence():
    """Detector ran, found nothing, and no classifier contradicted it."""
    verdict, _ = decide_verdict(
        None, None, 0, classifier_ran=False, detector_ran=True, **BANDS
    )
    assert verdict == "PASS"


def test_no_model_available_is_review_not_pass():
    """With nothing to judge on, the safe answer is escalation."""
    verdict, _ = decide_verdict(
        None, None, 0, classifier_ran=False, detector_ran=False, **BANDS
    )
    assert verdict == "REVIEW"


def test_defect_free_class_enables_a_real_pass():
    """With a 'good' class trained, a confident clean surface can PASS."""
    verdict, reason = decide_verdict(
        "good", 0.96, 0, defect_free_class="good", **BANDS
    )
    assert verdict == "PASS"
    assert "defect-free" in reason


def test_defect_free_class_below_band_is_reviewed():
    verdict, _ = decide_verdict("good", 0.70, 0, defect_free_class="good", **BANDS)
    assert verdict == "REVIEW", "a hesitant 'clean' call must not release material"


def test_model_disagreement_is_escalated():
    """Classifier says clean, detector drew a box — that must reach a human."""
    verdict, reason = decide_verdict(
        "good", 0.98, 1, defect_free_class="good", **BANDS
    )
    assert verdict == "REVIEW"
    assert "disagree" in reason


def test_band_boundaries_are_inclusive():
    assert decide_verdict("scratches", 0.85, 0, **BANDS)[0] == "FAIL"
    assert decide_verdict("scratches", 0.8499, 0, **BANDS)[0] == "REVIEW"
    assert decide_verdict("scratches", 0.60, 0, **BANDS)[0] == "REVIEW"


def _run_without_pytest() -> int:
    """Minimal runner so the file works even if pytest is not installed."""
    import inspect
    import tempfile
    import traceback

    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failures = 0
    for name, fn in tests:
        try:
            if "tmp_path" in inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory() as tmp:
                    fn(tmp_path=tmp)
            else:
                fn()
            print(f"  PASS  {name}")
        except Exception:
            failures += 1
            print(f"  FAIL  {name}")
            traceback.print_exc()

    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run_without_pytest())
