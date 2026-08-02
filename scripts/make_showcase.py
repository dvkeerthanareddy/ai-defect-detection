"""Generate the before/after images used on the public landing page.

The landing page shows real model output, not mock-ups: each pair is an actual
NEU-DET test image and the boxes the trained detector actually drew on it. Run
this after training to refresh them.

Detection runs on the native 200px image, then both the image and the box
coordinates are scaled up together — upscaling first and detecting second would
change what the model sees, and drawing 2px boxes on a 200px image then enlarging
would leave them blurry.

Usage
-----
    python scripts/make_showcase.py
    python scripts/make_showcase.py --scale 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.predict import CLASS_COLOURS, DefectInspector  # noqa: E402

# One example per defect type that shows well: a mix of tightly-boxed defects and
# the diffuse texture case, so the page is honest about what the detector can do.
SHOWCASE = [
    ("scratches", "Linear mechanical damage — sharply bounded, detector excels"),
    ("patches", "Irregular discoloured regions — highest detection score"),
    ("inclusion", "Non-metallic material rolled into the surface"),
    ("pitted_surface", "Clusters of small corrosion cavities"),
    ("rolled-in_scale", "Oxide scale pressed into the strip"),
    ("crazing", "Diffuse crack network — classifier leads, boxes are sparse"),
]

OUTPUT_DIR = ROOT / "web" / "static" / "img" / "showcase"


def draw_scaled(
    image: Image.Image, detections, classes: List[str], scale: int
) -> Image.Image:
    """Upscale the image, then draw boxes scaled to match."""
    width, height = image.size
    canvas = image.convert("RGB").resize(
        (width * scale, height * scale), Image.LANCZOS
    )
    draw = ImageDraw.Draw(canvas)

    line_width = max(2, scale)
    font_size = max(13, int(11 * scale * 0.62))
    for candidate in ("Helvetica.ttc", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(candidate, font_size)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default()

    for detection in detections:
        index = (
            classes.index(detection.label) if detection.label in classes else 0
        )
        colour = CLASS_COLOURS[index % len(CLASS_COLOURS)]
        x1, y1, x2, y2 = (value * scale for value in detection.box)
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=line_width)

        caption = f"{detection.label} {detection.confidence:.0%}"
        box = draw.textbbox((0, 0), caption, font=font)
        text_w, text_h = box[2] - box[0], box[3] - box[1]

        label_x = min(max(0.0, x1), max(0.0, canvas.width - text_w - 8))
        label_y = y1 - text_h - 6
        if label_y < 0:
            label_y = min(y2 + 3, canvas.height - text_h - 6)

        draw.rectangle(
            [label_x, label_y, label_x + text_w + 8, label_y + text_h + 6],
            fill=colour,
        )
        draw.text(
            (label_x + 4, label_y + 3), caption, fill=(255, 255, 255), font=font
        )

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--scale", type=int, default=2, help="upscale factor")
    args = parser.parse_args()

    cfg = load_config(args.config)
    inspector = DefectInspector(cfg)

    if not inspector.has_classifier():
        raise SystemExit(
            "No classifier weights found. Train the models first:\n"
            "  python -m src.train_classifier"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, object]] = []

    for defect, blurb in SHOWCASE:
        source_dir = cfg.path("processed_dir") / "test" / defect
        candidates = sorted(source_dir.glob("*.jpg"))
        if not candidates:
            print(f"  skipped {defect}: no test images at {source_dir}")
            continue

        # Prefer an example the detector actually boxed, so the "after" image has
        # something to show. Falls back to the first image for texture defects
        # where the detector legitimately finds nothing.
        chosen = candidates[0]
        chosen_result = None
        for path in candidates[:12]:
            with Image.open(path) as handle:
                image = handle.convert("RGB")
            result = inspector.inspect(image, image_name=path.name)
            if chosen_result is None:
                chosen, chosen_result = path, result
            if result.detections:
                chosen, chosen_result = path, result
                break

        with Image.open(chosen) as handle:
            original = handle.convert("RGB")

        scale = args.scale
        before = original.resize(
            (original.width * scale, original.height * scale), Image.LANCZOS
        )
        after = draw_scaled(
            original, chosen_result.detections, cfg.classes, scale
        )

        before_name = f"{defect}_before.jpg"
        after_name = f"{defect}_after.jpg"
        before.save(OUTPUT_DIR / before_name, quality=88, optimize=True)
        after.save(OUTPUT_DIR / after_name, quality=88, optimize=True)

        manifest.append(
            {
                "defect": defect,
                "blurb": blurb,
                "before": f"/static/img/showcase/{before_name}",
                "after": f"/static/img/showcase/{after_name}",
                "predicted": chosen_result.predicted_class,
                "confidence": round(chosen_result.confidence or 0.0, 4),
                "regions": len(chosen_result.detections),
                "verdict": chosen_result.verdict,
                "severity": chosen_result.severity,
                "source": chosen.name,
            }
        )
        print(
            f"  {defect:<18} {chosen.name:<24} "
            f"conf={chosen_result.confidence:.3f} "
            f"boxes={len(chosen_result.detections)}"
        )

    manifest_path = OUTPUT_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    total_kb = sum(
        p.stat().st_size for p in OUTPUT_DIR.glob("*.jpg")
    ) / 1024
    print(
        f"\n{len(manifest)} pair(s) written to {OUTPUT_DIR} ({total_kb:.0f} KB)\n"
        f"Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()
