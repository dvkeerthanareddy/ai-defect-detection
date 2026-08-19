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
# Every class in the taxonomy, so the landing page shows the full range the system
# covers rather than the six it started with. The blurbs say what the defect is and,
# where it matters, why the two models disagree on it — a texture defect the detector
# cannot box is a real property of the problem, not a gap to hide.
SHOWCASE = [
    # --- NEU-DET: hot-rolled strip -------------------------------------------
    ("scratches", "Linear mechanical damage — sharply bounded, detector excels"),
    ("patches", "Irregular discoloured regions — highest detection score"),
    ("inclusion", "Non-metallic material rolled into the surface"),
    ("pitted_surface", "Clusters of small corrosion cavities"),
    ("rolled-in_scale", "Oxide scale pressed into the strip"),
    ("crazing", "Diffuse crack network — classifier leads, boxes are sparse"),
    # --- GC10-DET: sheet metal ------------------------------------------------
    ("punching_hole", "Punching damage on formed sheet — crisp, high-scoring boxes"),
    ("weld_line", "Seam where two coils were joined; often paired with other faults"),
    ("crescent_gap", "Crescent-shaped edge loss from the shear"),
    ("water_spot", "Residual cooling water marks — faint, easily confused with oil"),
    ("oil_spot", "Lubricant contamination left on the surface"),
    ("silk_spot", "Fine streaked texture across the sheet"),
    ("rolled_pit", "Small indentations rolled into the sheet — the rarest class"),
    ("crease", "Fold line from handling — few training examples, weakest detection"),
    ("waist_folding", "Folding along the strip waist"),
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
    parser.add_argument(
        "--max-width",
        type=int,
        default=720,
        help="cap the written width; the largest on-page use is the card hover",
    )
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

        # NEU-DET crops are 200px and want upscaling to stay legible; GC10 plates
        # are 2048px and, doubled, produce ~1 MB files for something the landing
        # page renders at 130px wide. Fifteen classes of that is ~16 MB of imagery
        # on the first page a plant loads over its own network. Upscale first, then
        # cap — so the small crops still gain and the large plates stop being
        # shipped at twenty times the resolution anyone sees.
        if before.width > args.max_width:
            ratio = args.max_width / before.width
            target = (args.max_width, max(1, round(before.height * ratio)))
            before = before.resize(target, Image.LANCZOS)
            after = after.resize(target, Image.LANCZOS)

        before_name = f"{defect}_before.jpg"
        after_name = f"{defect}_after.jpg"
        before.save(OUTPUT_DIR / before_name, quality=86, optimize=True)
        after.save(OUTPUT_DIR / after_name, quality=86, optimize=True)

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
