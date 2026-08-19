"""Turn MT-Defect's segmentation masks into Pascal VOC bounding boxes.

The magnetic-tile corpus ships each surface as ``<stem>.jpg`` with a pixel mask
``<stem>.png`` beside it. Two things follow from that:

1. **The masks must not be treated as images.** They sit in the same folder with
   the same stem, and a file scan sees two "photographs" per surface. The dataset
   entry in ``configs/config.yaml`` excludes ``*.png`` for exactly this reason.

2. **The masks are better than nothing for detection.** A mask is strictly more
   information than a box, so the boxes are derived rather than hand-drawn: each
   connected white region becomes one ``<object>``. Deriving per-region boxes
   matters — a tile with four blowholes should train the detector on four small
   targets, not one box spanning the whole cluster.

Defect-free tiles get an XML with **no objects**, deliberately. YOLO reads that as
a true-negative background image, and training on verified-clean surfaces is what
teaches a detector not to invent regions on good plate. Dropping those files would
throw away the most useful part of this corpus.

Usage
-----
    python scripts/prepare_mt_defect.py
    python scripts/prepare_mt_defect.py --min-area 12 --dry-run
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_DIR = ROOT / "data" / "raw" / "MT-Defect"

# Folder name -> canonical taxonomy class. Written straight into the XML so the
# annotation is readable on its own, without needing the alias table to interpret
# it. "MT_Free" maps to no class at all: it is the absence of a defect.
FOLDER_TO_CLASS: Dict[str, str] = {
    "MT_Blowhole": "blowhole",
    "MT_Break": "break",
    "MT_Crack": "crack",
    "MT_Fray": "fray",
    "MT_Uneven": "uneven_grind",
    "MT_Free": "",
}

# Masks are anti-aliased at the edges, so a mid-grey threshold separates the
# region from its feathering. Anything at or below this is treated as background.
MASK_THRESHOLD = 127


def boxes_from_mask(mask_path: Path, min_area: int) -> Tuple[List[Tuple[int, int, int, int]], bool]:
    """Bounding box per connected white region.

    Returns ``(boxes, mask_readable)``. Regions below ``min_area`` pixels are
    dropped as mask noise — at that size the box would be smaller than the
    detector's stride and would only teach it to fire on compression artefacts.
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return [], False

    binary = (mask > MASK_THRESHOLD).astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, 8)

    boxes: List[Tuple[int, int, int, int]] = []
    for index in range(1, count):                 # 0 is the background component
        x, y, width, height, area = stats[index]
        if area < min_area:
            continue
        boxes.append((int(x), int(y), int(x + width), int(y + height)))
    return boxes, True


def write_voc(
    xml_path: Path,
    image_path: Path,
    size: Tuple[int, int],
    label: str,
    boxes: List[Tuple[int, int, int, int]],
) -> None:
    width, height = size
    annotation = ET.Element("annotation")
    ET.SubElement(annotation, "folder").text = image_path.parent.name
    ET.SubElement(annotation, "filename").text = image_path.name
    ET.SubElement(annotation, "path").text = str(image_path)

    size_element = ET.SubElement(annotation, "size")
    ET.SubElement(size_element, "width").text = str(width)
    ET.SubElement(size_element, "height").text = str(height)
    ET.SubElement(size_element, "depth").text = "3"
    ET.SubElement(annotation, "segmented").text = "0"

    for x1, y1, x2, y2 in boxes:
        obj = ET.SubElement(annotation, "object")
        ET.SubElement(obj, "name").text = label
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(x1)
        ET.SubElement(bndbox, "ymin").text = str(y1)
        ET.SubElement(bndbox, "xmax").text = str(x2)
        ET.SubElement(bndbox, "ymax").text = str(y2)

    ET.ElementTree(annotation).write(xml_path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR))
    parser.add_argument(
        "--min-area", type=int, default=12, help="drop mask regions below this many pixels"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.exists():
        raise SystemExit(
            f"{dataset_dir} not found. Clone it first:\n"
            "  git clone --depth 1 "
            "https://github.com/abin24/Magnetic-tile-defect-datasets..git "
            "data/raw/MT-Defect"
        )

    written = 0
    box_total = 0
    per_class: Counter = Counter()
    boxes_per_class: Counter = Counter()
    missing_mask: List[Path] = []
    empty_defect_masks: List[Path] = []

    for folder, label in sorted(FOLDER_TO_CLASS.items()):
        image_dir = dataset_dir / folder / "Imgs"
        if not image_dir.exists():
            print(f"  {folder}: no Imgs/ directory, skipped")
            continue

        for image_path in sorted(image_dir.glob("*.jpg")):
            mask_path = image_path.with_suffix(".png")
            if not mask_path.exists():
                missing_mask.append(image_path)
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                missing_mask.append(image_path)
                continue
            height, width = image.shape[:2]

            if label:
                boxes, readable = boxes_from_mask(mask_path, args.min_area)
                if not readable:
                    missing_mask.append(image_path)
                    continue
                # A defect image whose mask yields nothing would silently become a
                # background example and teach the detector that this surface is
                # clean — the opposite of the truth. Report it and skip it.
                if not boxes:
                    empty_defect_masks.append(image_path)
                    continue
            else:
                boxes = []                        # defect-free: a true negative

            per_class[label or "defect_free"] += 1
            boxes_per_class[label or "defect_free"] += len(boxes)
            box_total += len(boxes)

            if not args.dry_run:
                write_voc(
                    image_path.with_suffix(".xml"),
                    image_path,
                    (width, height),
                    label,
                    boxes,
                )
            written += 1

    print(f"\n{'class':<16}{'images':>8}{'boxes':>8}{'boxes/img':>11}")
    print("-" * 43)
    for name in sorted(per_class):
        images = per_class[name]
        boxes = boxes_per_class[name]
        print(f"{name:<16}{images:>8}{boxes:>8}{boxes / images:>11.2f}")
    print("-" * 43)
    print(f"{'TOTAL':<16}{written:>8}{box_total:>8}")

    if empty_defect_masks:
        print(
            f"\n{len(empty_defect_masks)} defect image(s) had an empty mask and were "
            f"skipped rather than written as clean:"
        )
        for path in empty_defect_masks[:5]:
            print(f"  {path.relative_to(dataset_dir)}")
    if missing_mask:
        print(f"\n{len(missing_mask)} image(s) had no readable mask, skipped.")

    if args.dry_run:
        print("\nDry run — no XML written.")
    else:
        print(f"\nWrote {written} VOC annotation(s) beside the images.")


if __name__ == "__main__":
    main()
