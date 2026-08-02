"""Generate synthetic steel-surface images for smoke-testing the pipeline.

WHAT THIS IS FOR
----------------
This is **not** a substitute for NEU-DET and metrics measured on it are
meaningless. It exists so the full pipeline — split, train, evaluate, YOLO
conversion, Streamlit app — can be exercised end to end on a machine that has no
copy of the dataset (and in CI). Every image is procedurally drawn.

It reproduces the NEU-DET *detection* layout, including Pascal VOC annotations,
so ``src.prepare_data`` and ``src.prepare_yolo`` see the same shapes they would
see with the real download::

    data/raw/NEU-DET/IMAGES/<class>/<class>_<n>.jpg
    data/raw/NEU-DET/ANNOTATIONS/<class>/<class>_<n>.xml

Usage
-----
    python scripts/generate_sample_data.py                 # 40 images/class
    python scripts/generate_sample_data.py --per-class 12
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, set_seed  # noqa: E402

Box = Tuple[int, int, int, int]  # (xmin, ymin, xmax, ymax)


def steel_background(size: int, rng: np.random.Generator) -> np.ndarray:
    """A plausible brushed-metal base: mid grey, directional grain, vignetting."""
    base = rng.normal(loc=140, scale=8, size=(size, size))

    # Horizontal rolling grain — low-frequency stripes along the strip direction.
    grain = np.sin(np.linspace(0, rng.uniform(6, 18), size))[:, None] * rng.uniform(3, 9)
    base += grain

    # Gentle illumination gradient, as from a single overhead lamp.
    yy, xx = np.mgrid[0:size, 0:size] / size
    base += 18 * (1 - ((xx - rng.uniform(0.3, 0.7)) ** 2 + (yy - 0.5) ** 2))

    return base


def _clip(value: int, size: int) -> int:
    return int(max(0, min(size - 1, value)))


def _draw_line(
    canvas: np.ndarray,
    start: Tuple[int, int],
    end: Tuple[int, int],
    intensity: float,
    thickness: int,
) -> None:
    """Rasterise a thick line by sampling points along it (no cv2 dependency)."""
    size = canvas.shape[0]
    steps = int(max(abs(end[0] - start[0]), abs(end[1] - start[1]))) + 1
    for x, y in zip(
        np.linspace(start[0], end[0], steps), np.linspace(start[1], end[1], steps)
    ):
        x0, x1 = _clip(int(x) - thickness, size), _clip(int(x) + thickness + 1, size)
        y0, y1 = _clip(int(y) - thickness, size), _clip(int(y) + thickness + 1, size)
        canvas[y0:y1, x0:x1] += intensity


def draw_defect(
    canvas: np.ndarray, defect: str, rng: np.random.Generator
) -> List[Box]:
    """Paint a class-appropriate defect and return its bounding box(es)."""
    size = canvas.shape[0]
    boxes: List[Box] = []

    if defect == "scratches":
        for _ in range(rng.integers(1, 3)):
            x0, y0 = rng.integers(0, size, size=2)
            angle = rng.uniform(0, np.pi)
            length = rng.integers(size // 2, size)
            x1 = _clip(int(x0 + length * np.cos(angle)), size)
            y1 = _clip(int(y0 + length * np.sin(angle)), size)
            _draw_line(canvas, (x0, y0), (x1, y1), rng.uniform(35, 70), 1)
            pad = 4
            boxes.append(
                (
                    _clip(min(x0, x1) - pad, size),
                    _clip(min(y0, y1) - pad, size),
                    _clip(max(x0, x1) + pad, size),
                    _clip(max(y0, y1) + pad, size),
                )
            )

    elif defect == "crazing":
        # A dense network of short cracks covering most of the frame.
        xs, ys = [], []
        for _ in range(rng.integers(25, 45)):
            x0, y0 = rng.integers(0, size, size=2)
            angle = rng.uniform(0, 2 * np.pi)
            length = rng.integers(8, 26)
            x1 = _clip(int(x0 + length * np.cos(angle)), size)
            y1 = _clip(int(y0 + length * np.sin(angle)), size)
            _draw_line(canvas, (x0, y0), (x1, y1), -rng.uniform(25, 45), 0)
            xs += [x0, x1]
            ys += [y0, y1]
        boxes.append(
            (_clip(min(xs), size), _clip(min(ys), size), _clip(max(xs), size), _clip(max(ys), size))
        )

    elif defect == "inclusion":
        for _ in range(rng.integers(1, 4)):
            cx, cy = rng.integers(20, size - 20, size=2)
            half_w, half_h = rng.integers(8, 26), rng.integers(3, 9)
            yy, xx = np.mgrid[0:size, 0:size]
            mask = ((xx - cx) / half_w) ** 2 + ((yy - cy) / half_h) ** 2 <= 1
            canvas[mask] -= rng.uniform(45, 75)
            boxes.append(
                (
                    _clip(cx - half_w - 2, size),
                    _clip(cy - half_h - 2, size),
                    _clip(cx + half_w + 2, size),
                    _clip(cy + half_h + 2, size),
                )
            )

    elif defect == "patches":
        cx, cy = rng.integers(40, size - 40, size=2)
        radius = rng.integers(25, 55)
        yy, xx = np.mgrid[0:size, 0:size]
        distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        # Soft-edged blob: falls off smoothly rather than a hard disc.
        falloff = np.clip(1 - distance / radius, 0, 1) ** 1.5
        canvas += falloff * rng.choice([-1, 1]) * rng.uniform(35, 60)
        boxes.append(
            (
                _clip(cx - radius, size),
                _clip(cy - radius, size),
                _clip(cx + radius, size),
                _clip(cy + radius, size),
            )
        )

    elif defect == "pitted_surface":
        centres = rng.integers(15, size - 15, size=(rng.integers(30, 60), 2))
        yy, xx = np.mgrid[0:size, 0:size]
        for cx, cy in centres:
            radius = rng.integers(2, 5)
            canvas[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2] -= rng.uniform(40, 70)
        boxes.append(
            (
                _clip(centres[:, 0].min() - 4, size),
                _clip(centres[:, 1].min() - 4, size),
                _clip(centres[:, 0].max() + 4, size),
                _clip(centres[:, 1].max() + 4, size),
            )
        )

    elif defect == "rolled-in_scale":
        # Dark irregular streaks aligned with the rolling direction.
        for _ in range(rng.integers(2, 5)):
            y0 = rng.integers(10, size - 10)
            x0 = rng.integers(0, size // 2)
            length = rng.integers(size // 3, size - x0)
            wobble = rng.uniform(2, 7)
            xs = np.arange(x0, x0 + length)
            ys = y0 + wobble * np.sin(np.linspace(0, rng.uniform(2, 5), len(xs)))
            for x, y in zip(xs, ys):
                canvas[
                    _clip(int(y) - 2, size) : _clip(int(y) + 3, size),
                    _clip(int(x), size) : _clip(int(x) + 1, size),
                ] -= rng.uniform(35, 60)
            boxes.append(
                (
                    _clip(x0 - 2, size),
                    _clip(int(ys.min()) - 4, size),
                    _clip(x0 + length + 2, size),
                    _clip(int(ys.max()) + 4, size),
                )
            )

    else:
        raise ValueError(f"No synthetic recipe for class {defect!r}")

    # Drop boxes that ended up with no area after clipping.
    return [b for b in boxes if b[2] - b[0] >= 4 and b[3] - b[1] >= 4]


def write_voc_annotation(
    path: Path, image_name: str, size: int, defect: str, boxes: List[Box]
) -> None:
    annotation = ET.Element("annotation")
    ET.SubElement(annotation, "folder").text = defect
    ET.SubElement(annotation, "filename").text = image_name

    size_element = ET.SubElement(annotation, "size")
    ET.SubElement(size_element, "width").text = str(size)
    ET.SubElement(size_element, "height").text = str(size)
    ET.SubElement(size_element, "depth").text = "1"

    for xmin, ymin, xmax, ymax in boxes:
        obj = ET.SubElement(annotation, "object")
        ET.SubElement(obj, "name").text = defect
        ET.SubElement(obj, "difficult").text = "0"
        box = ET.SubElement(obj, "bndbox")
        ET.SubElement(box, "xmin").text = str(xmin)
        ET.SubElement(box, "ymin").text = str(ymin)
        ET.SubElement(box, "xmax").text = str(xmax)
        ET.SubElement(box, "ymax").text = str(ymax)

    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(annotation).write(path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--per-class", type=int, default=40, help="images per class")
    parser.add_argument("--size", type=int, default=200, help="image edge in pixels")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    raw_dir = cfg.path("raw_dir")
    images_root = raw_dir / "IMAGES"
    annotations_root = raw_dir / "ANNOTATIONS"

    total_images, total_boxes = 0, 0
    for defect in cfg.classes:
        for index in range(1, args.per_class + 1):
            canvas = steel_background(args.size, rng)
            boxes = draw_defect(canvas, defect, rng)
            # Sensor noise last, so it sits on top of the defect like real capture.
            canvas += rng.normal(0, 4, canvas.shape)

            # A 2-D uint8 array is inferred as mode "L"; passing mode= is deprecated.
            image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
            name = f"{defect}_{index}.jpg"
            destination = images_root / defect / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination, quality=92)

            write_voc_annotation(
                annotations_root / defect / f"{defect}_{index}.xml",
                name,
                args.size,
                defect,
                boxes,
            )
            total_images += 1
            total_boxes += len(boxes)

    marker = raw_dir / "SYNTHETIC_DATA_README.txt"
    marker.write_text(
        "These images are PROCEDURALLY GENERATED by scripts/generate_sample_data.py.\n"
        "They exist only to smoke-test the pipeline. Any accuracy measured on them\n"
        "says nothing about real defect detection performance. Replace this folder\n"
        "with the real NEU-DET download before reporting metrics.\n",
        encoding="utf-8",
    )

    print(
        f"Generated {total_images} synthetic images "
        f"({args.per_class}/class) and {total_boxes} boxes\n"
        f"  images      : {images_root}\n"
        f"  annotations : {annotations_root}\n\n"
        "REMINDER: synthetic data — for pipeline testing only, not for reported metrics.\n"
        "Next: python -m src.prepare_data"
    )


if __name__ == "__main__":
    main()
