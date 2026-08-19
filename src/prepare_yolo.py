"""Build a YOLO-format dataset from the NEU-DET Pascal VOC annotations.

NEU-DET ships bounding boxes as one VOC XML file per image. Ultralytics expects
a different layout: one ``.txt`` per image holding ``class cx cy w h`` with all
four box values normalised to [0, 1], plus a ``data.yaml`` describing the splits.

This script reads the manifest written by ``src.prepare_data`` (so the
train/val/test assignment is *identical* for both models — otherwise the
detector could be validated on images the classifier trained on) and emits::

    data/yolo/images/{train,val,test}/*.jpg
    data/yolo/labels/{train,val,test}/*.txt
    data/yolo/data.yaml

Usage
-----
    python -m src.prepare_yolo
"""

from __future__ import annotations

import argparse
import csv
import shutil
import xml.etree.ElementTree as ET

# Share of the training set allowed to be defect-free background images.
BACKGROUND_RATIO = 0.10
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from PIL import Image

from src.config import Config, load_config


def _normalise(text: str) -> str:
    return text.lower().replace("-", "").replace("_", "").replace(" ", "")


def voc_to_yolo(
    xml_path: Path,
    image_path: Path,
    class_lookup: Dict[str, int],
) -> Tuple[List[str], Counter]:
    """Convert one VOC annotation file into YOLO label lines.

    Returns the label lines plus a counter of problems encountered, so the
    caller can report how much of the annotation set was usable.
    """
    problems: Counter = Counter()
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        problems["unparseable_xml"] += 1
        return [], problems

    # Trust the image file over the XML's <size> block: some NEU-DET copies
    # have stale or missing dimensions, which would silently skew every box.
    try:
        with Image.open(image_path) as img:
            width, height = img.size
    except Exception:
        size = root.find("size")
        if size is None:
            problems["no_image_size"] += 1
            return [], problems
        width = int(float(size.findtext("width", "0")))
        height = int(float(size.findtext("height", "0")))

    if width <= 0 or height <= 0:
        problems["no_image_size"] += 1
        return [], problems

    lines: List[str] = []
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip()
        class_id = class_lookup.get(_normalise(raw_name))
        if class_id is None:
            problems[f"unknown_class:{raw_name or 'blank'}"] += 1
            continue

        box = obj.find("bndbox")
        if box is None:
            problems["missing_bndbox"] += 1
            continue

        try:
            xmin = float(box.findtext("xmin", "nan"))
            ymin = float(box.findtext("ymin", "nan"))
            xmax = float(box.findtext("xmax", "nan"))
            ymax = float(box.findtext("ymax", "nan"))
        except ValueError:
            problems["bad_coordinates"] += 1
            continue

        # Clamp to the image, then drop anything that collapsed to zero area.
        xmin, xmax = max(0.0, min(xmin, xmax)), min(float(width), max(xmin, xmax))
        ymin, ymax = max(0.0, min(ymin, ymax)), min(float(height), max(ymin, ymax))
        if xmax - xmin < 1 or ymax - ymin < 1:
            problems["degenerate_box"] += 1
            continue

        cx = ((xmin + xmax) / 2) / width
        cy = ((ymin + ymax) / 2) / height
        bw = (xmax - xmin) / width
        bh = (ymax - ymin) / height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    # Deliberately not flagged as a problem here. "No boxes" is only a fault once
    # you know the image's class, which this function does not: for a defect-free
    # surface it is the correct and useful answer. The caller decides and counts.
    return lines, problems


def read_manifest(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise SystemExit(
            f"Manifest not found at {path}. Run `python -m src.prepare_data` first."
        )
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build(cfg: Config, use_symlinks: bool) -> Optional[Path]:
    classes = cfg.classes
    class_lookup = {_normalise(name): idx for idx, name in enumerate(classes)}

    # Fold every dataset's alias map in, so a VOC <name> written in another
    # dataset's vocabulary resolves to the shared class id instead of being
    # counted as an unknown class and dropped.
    for dataset in cfg.datasets:
        for source, target in (dataset.get("aliases") or {}).items():
            if target in classes:
                class_lookup[_normalise(str(source))] = classes.index(target)

    rows = read_manifest(cfg.path("metrics_dir") / "manifest.csv")
    annotated = [r for r in rows if r["annotation_path"]]
    if not annotated:
        print(
            "No bounding-box annotations found in the manifest.\n"
            "The NEU-DET *classification* release has images only; the detection\n"
            "release adds an ANNOTATIONS folder of VOC XML files. Without it the\n"
            "YOLO model cannot be trained — the classifier still can be."
        )
        return None

    yolo_dir = cfg.path("yolo_dir")
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)

    counts: Counter = Counter()
    problems: Counter = Counter()
    boxes_per_class: Counter = Counter()

    # Background images are capped rather than taken wholesale. MT-Defect offers
    # 952 clean tiles against ~1 800 annotated defect images; feeding all of them
    # in would make a third of the training set empty and bias the detector towards
    # predicting nothing, trading the recall that makes it useful for a precision
    # gain nobody asked for. Ultralytics' own guidance is roughly 10% backgrounds,
    # which is what this budget expresses. The surplus is reported, never silent.
    defect_free_class = str(cfg.inference.get("defect_free_class") or "")
    defect_rows: Counter = Counter()
    for row in annotated:
        if row["class"] != defect_free_class:
            defect_rows[row["split"]] += 1
    background_budget = {
        split: int(round(total * BACKGROUND_RATIO)) for split, total in defect_rows.items()
    }
    backgrounds_kept: Counter = Counter()

    for row in annotated:
        split, image_path = row["split"], Path(row["image_path"])
        xml_path = Path(row["annotation_path"])
        if not image_path.exists() or not xml_path.exists():
            problems["missing_file"] += 1
            continue

        lines, issues = voc_to_yolo(xml_path, image_path, class_lookup)
        problems.update(issues)

        if not lines:
            # An annotation with no boxes is one of two very different things.
            #
            # A *defect-free* surface is a genuine training signal: YOLO reads an
            # empty label file as a background image, and showing it verified-clean
            # product is what stops it inventing regions on good plate. Discarding
            # those throws away the most useful part of the MT-Defect corpus.
            #
            # Anything else with no boxes is a broken annotation, and keeping it
            # would teach the detector that a defective surface is clean — the
            # opposite of the truth. Those stay skipped.
            if row["class"] != defect_free_class:
                problems["no_valid_objects"] += 1
                continue
            if backgrounds_kept[split] >= background_budget.get(split, 0):
                problems["background_over_budget"] += 1
                continue
            backgrounds_kept[split] += 1

        for line in lines:
            boxes_per_class[classes[int(line.split()[0])]] += 1

        image_dir = yolo_dir / "images" / split
        label_dir = yolo_dir / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        destination = image_dir / image_path.name
        if not destination.exists():
            if use_symlinks:
                destination.symlink_to(image_path.resolve())
            else:
                shutil.copy2(image_path, destination)

        # Ultralytics pairs an image with its label by identical stem. A truly
        # empty file — not one holding a stray newline — is the correct encoding
        # for a background image.
        (label_dir / f"{image_path.stem}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else "", encoding="utf-8"
        )
        counts[split] += 1

    if not counts:
        print("No usable annotations could be converted. Nothing written.")
        return None

    data_yaml = yolo_dir / "data.yaml"
    payload = {
        # Ultralytics resolves the split paths relative to `path`.
        "path": str(yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    if counts.get("test"):
        payload["test"] = "images/test"

    with open(data_yaml, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)

    print(f"\nYOLO dataset written to {yolo_dir}")
    print(f"  images — " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    print(f"  boxes  — {sum(boxes_per_class.values())} total")
    for name in classes:
        print(f"      {name:<20}{boxes_per_class[name]:>6}")
    if problems:
        print("  skipped/repaired:")
        for reason, n in problems.most_common():
            print(f"      {reason}: {n}")
    print(f"\ndata.yaml: {data_yaml}")
    print("Next: python -m src.train_detector")
    return data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--link", action="store_true", help="symlink images instead of copying"
    )
    args = parser.parse_args()
    build(load_config(args.config), args.link)


if __name__ == "__main__":
    main()
