"""Inference: classification, detection and the combined inspection decision.

This is the layer the Streamlit app and the CLI both call, so the decision logic
lives in exactly one place. It wraps the two models in a small
``DefectInspector`` that loads weights lazily — the app should still start if
only one of the two models has been trained.

The inspection verdict is deliberately more than ``argmax``. On a real line a
low-confidence prediction must not be silently treated as a class label, so a
result can come back as REVIEW rather than PASS/FAIL and get routed to a human.

Usage
-----
    python -m src.predict --image path/to/plate.jpg
    python -m src.predict --dir data/processed/test/scratches --limit 20
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from src.config import Config, get_device, load_config
from src.datasets import build_inference_transform
from src.model import load_checkpoint

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Verdicts the inspection layer can return.
PASS = "PASS"
FAIL = "FAIL"
REVIEW = "REVIEW"

# Distinct box colours per class index, reused by the app's legend.
CLASS_COLOURS = [
    (239, 68, 68),    # red
    (59, 130, 246),   # blue
    (245, 158, 11),   # amber
    (16, 185, 129),   # green
    (168, 85, 247),   # purple
    (236, 72, 153),   # pink
]


@dataclass
class Detection:
    """One localised defect."""

    label: str
    confidence: float
    # Pixel coordinates in the original image, (x1, y1, x2, y2).
    box: Tuple[float, float, float, float]

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class InspectionResult:
    """Everything the UI needs about one inspected image."""

    image_name: str
    verdict: str
    predicted_class: Optional[str] = None
    confidence: Optional[float] = None
    # "high" | "medium" | "low" — which decision band the confidence fell into.
    confidence_band: Optional[str] = None
    # Plain-language explanation of why this verdict was reached, shown in the UI
    # so an engineer never has to guess what the rule did.
    decision_reason: str = ""
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    detections: List[Detection] = field(default_factory=list)
    defect_area_fraction: float = 0.0
    severity: str = "none"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["detections"] = [asdict(d) for d in self.detections]
        return payload


def severity_from_area(area_fraction: float, defect_count: int) -> str:
    """Bucket a defect into a severity band.

    Thresholds are a documented engineering choice, not a learned quantity: on a
    real line they would be set from the customer's acceptance spec. They are
    kept here so the rule is explicit and auditable rather than buried in the UI.
    """
    if defect_count == 0:
        return "none"
    if area_fraction >= 0.15 or defect_count >= 5:
        return "critical"
    if area_fraction >= 0.05 or defect_count >= 3:
        return "major"
    return "minor"


def decide_verdict(
    predicted_class: Optional[str],
    confidence: Optional[float],
    detection_count: int,
    *,
    high_confidence: float,
    review_confidence: float,
    defect_free_class: Optional[str] = None,
    classifier_ran: bool = True,
    detector_ran: bool = True,
) -> Tuple[str, str]:
    """Map model output onto PASS / FAIL / REVIEW. Returns ``(verdict, reason)``.

    Three confidence bands:

    ==================  ==========================================
    high (>= high)      act on the model automatically
    medium (>= review)  send to a quality engineer
    low  (< review)     send to a quality engineer
    ==================  ==========================================

    **The direction of the mapping matters.** High confidence means the model is
    sure *which defect* it is looking at, so it maps to FAIL, not PASS. Low
    confidence does not mean "defective" — it means "unknown", so it maps to
    REVIEW rather than to an automatic rejection. Wiring it the other way round
    would auto-reject every surface the model simply could not read.

    ``PASS`` therefore requires positive evidence of a *good* surface. Two ways to
    get it:

    * a detector that ran and found no defect region, with no confident
      classification to contradict it; or
    * a ``defect_free_class`` (e.g. ``good``) predicted at high confidence — only
      possible if the deployment trained one, which NEU-DET alone cannot provide
      because every one of its 1 800 images contains a defect.
    """
    boxed = detection_count > 0
    confident = confidence is not None and confidence >= high_confidence
    uncertain = confidence is not None and confidence < review_confidence

    # A model that was asked for but is missing leaves us with nothing to judge.
    if not classifier_ran and not detector_ran:
        return REVIEW, "No model was available to inspect this surface."

    # An explicit defect-free class, when the deployment has one.
    if defect_free_class and predicted_class == defect_free_class:
        if boxed:
            return (
                REVIEW,
                "Classified as defect-free, but the detector localised a region — "
                "the two models disagree.",
            )
        if confident:
            return PASS, "Classified as a defect-free surface with high confidence."
        return REVIEW, (
            f"Looks defect-free but confidence {confidence:.2f} is below the "
            f"{high_confidence:.2f} band required to release automatically."
        )

    # A localised region is direct evidence, independent of the classifier.
    if boxed:
        plural = "" if detection_count == 1 else "s"
        return FAIL, (
            f"{detection_count} defect region{plural} localised on the surface."
        )

    if confidence is not None:
        if confident:
            return FAIL, (
                f"Classified as {predicted_class} with {confidence:.2f} confidence, "
                f"at or above the {high_confidence:.2f} automatic band."
            )
        if uncertain:
            return REVIEW, (
                f"Confidence {confidence:.2f} is below {review_confidence:.2f} — "
                "too low to act on. Routed to a quality engineer."
            )
        return REVIEW, (
            f"Confidence {confidence:.2f} sits in the review band "
            f"({review_confidence:.2f}–{high_confidence:.2f}). "
            "Routed to a quality engineer."
        )

    # Detector ran alone and found nothing.
    return PASS, "No defect region was localised and no classifier contradicted it."


class DefectInspector:
    """Loads the two models on demand and runs the inspection pipeline."""

    def __init__(self, cfg: Config, device: Optional[str] = None) -> None:
        self.cfg = cfg
        self.device = device or get_device()
        self._classifier: Optional[torch.nn.Module] = None
        self._classes: List[str] = []
        self._transform = None
        self._detector = None
        self._detector_names: Dict[int, str] = {}
        # Populated by load_detector when the detector's classes are a subset of
        # the configured taxonomy; surfaced on the admin System page.
        self.detector_taxonomy_gap: List[str] = []

    # ---- model loading ----------------------------------------------------

    @property
    def classifier_path(self) -> Path:
        return self.cfg.path("models_dir") / "classifier.pt"

    @property
    def detector_path(self) -> Path:
        return self.cfg.path("models_dir") / "detector.pt"

    def has_classifier(self) -> bool:
        return self.classifier_path.exists()

    def has_detector(self) -> bool:
        return self.detector_path.exists()

    def load_classifier(self) -> None:
        if self._classifier is not None:
            return
        model, classes, image_size, _ = load_checkpoint(
            self.classifier_path, device=self.device
        )
        self._classifier = model
        self._classes = classes
        self._transform = build_inference_transform(image_size)

    def load_detector(self) -> None:
        if self._detector is not None:
            return
        if not self.has_detector():
            raise FileNotFoundError(
                f"No detector weights at {self.detector_path}. "
                "Train one with `python -m src.train_detector`."
            )
        from ultralytics import YOLO

        self._detector = YOLO(str(self.detector_path))
        self._detector_names = dict(self._detector.names)

        # A detector trained on an older, smaller taxonomy loads and runs
        # perfectly happily — it simply cannot localise the classes it never saw.
        # That is a capability gap, not an error, so it must be visible rather
        # than silently narrowing what the system detects.
        missing = [c for c in self.cfg.classes if c not in self._detector_names.values()]
        if missing:
            self.detector_taxonomy_gap = missing
            print(
                f"Warning: the detector was trained on "
                f"{len(self._detector_names)} class(es) but the taxonomy has "
                f"{len(self.cfg.classes)}. It cannot localise: "
                f"{', '.join(missing)}. Retrain with `python -m src.train_detector`."
            )

    # ---- individual models ------------------------------------------------

    def classify(self, image: Image.Image) -> Tuple[str, float, Dict[str, float]]:
        """Return ``(top_class, confidence, {class: probability})``."""
        self.load_classifier()
        assert self._classifier is not None and self._transform is not None

        tensor = self._transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probabilities = F.softmax(self._classifier(tensor), dim=1)[0].cpu().numpy()

        ranked = {
            self._classes[i]: round(float(probabilities[i]), 4)
            for i in np.argsort(-probabilities)
        }
        top_class = next(iter(ranked))
        return top_class, ranked[top_class], ranked

    def detect(
        self,
        image: Image.Image,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> List[Detection]:
        self.load_detector()
        assert self._detector is not None

        conf = (
            conf_threshold
            if conf_threshold is not None
            else float(self.cfg.inference["detector_conf_threshold"])
        )
        iou = (
            iou_threshold
            if iou_threshold is not None
            else float(self.cfg.inference["detector_iou_threshold"])
        )

        results = self._detector.predict(
            source=image.convert("RGB"), conf=conf, iou=iou, verbose=False
        )
        detections: List[Detection] = []
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls.item())
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        label=self._detector_names.get(class_id, str(class_id)),
                        confidence=round(float(box.conf.item()), 4),
                        box=(x1, y1, x2, y2),
                    )
                )
        # Most confident first, so the UI lists the important box at the top.
        return sorted(detections, key=lambda d: -d.confidence)

    # ---- combined decision ------------------------------------------------

    def inspect(
        self,
        image: Image.Image,
        image_name: str = "image",
        use_classifier: bool = True,
        use_detector: bool = True,
        conf_threshold: Optional[float] = None,
    ) -> InspectionResult:
        """Run the available models and fold their output into one verdict."""
        result = InspectionResult(image_name=image_name, verdict=REVIEW)

        inference = self.cfg.inference
        high_confidence = float(inference["high_confidence"])
        review_confidence = float(inference["review_confidence"])
        defect_free_class = inference.get("defect_free_class") or None

        if use_classifier and self.has_classifier():
            label, confidence, probabilities = self.classify(image)
            result.predicted_class = label
            result.confidence = confidence
            result.class_probabilities = probabilities
            result.confidence_band = (
                "high"
                if confidence >= high_confidence
                else "medium"
                if confidence >= review_confidence
                else "low"
            )
        elif use_classifier:
            result.notes.append("Classifier weights not found; skipped.")

        if use_detector and self.has_detector():
            result.detections = self.detect(image, conf_threshold=conf_threshold)
            if result.detections:
                image_area = float(image.width * image.height) or 1.0
                # Boxes may overlap, so this is an upper bound on affected area.
                total = sum(d.area for d in result.detections)
                result.defect_area_fraction = round(min(total / image_area, 1.0), 4)
        elif use_detector:
            result.notes.append("Detector weights not found; skipped.")

        result.severity = severity_from_area(
            result.defect_area_fraction, len(result.detections)
        )

        # Severity is derived from boxes, so a confidently-classified surface with
        # no boxes would otherwise read "severity: none" right next to a FAIL
        # verdict. That is a real case, not a bug — the detector is weakest on
        # whole-surface texture defects like crazing where there is no tight box —
        # so name it instead of implying the surface is clean.
        confident_classification = (
            result.confidence is not None and result.confidence >= high_confidence
        )
        if not result.detections and confident_classification:
            result.severity = "unlocalised"
            result.notes.append(
                "Classified as a defect but no region was localised — typical of "
                "whole-surface texture defects. Severity needs a human estimate."
            )

        result.verdict, reason = decide_verdict(
            predicted_class=result.predicted_class,
            confidence=result.confidence,
            detection_count=len(result.detections),
            high_confidence=high_confidence,
            review_confidence=review_confidence,
            defect_free_class=defect_free_class,
            classifier_ran=use_classifier and self.has_classifier(),
            detector_ran=use_detector and self.has_detector(),
        )
        result.decision_reason = reason

        return result


def draw_detections(
    image: Image.Image, detections: Sequence[Detection], classes: Sequence[str]
) -> Image.Image:
    """Return a copy of ``image`` with labelled boxes drawn on it."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)

    # Line width scales with image size so boxes stay visible when upscaled.
    width = max(2, int(min(annotated.size) * 0.006))
    try:
        font = ImageFont.truetype("Helvetica.ttc", max(12, int(min(annotated.size) * 0.04)))
    except OSError:
        font = ImageFont.load_default()

    for detection in detections:
        index = classes.index(detection.label) if detection.label in classes else 0
        colour = CLASS_COLOURS[index % len(CLASS_COLOURS)]
        x1, y1, x2, y2 = detection.box
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=width)

        caption = f"{detection.label} {detection.confidence:.2f}"
        text_box = draw.textbbox((0, 0), caption, font=font)
        text_w, text_h = text_box[2] - text_box[0], text_box[3] - text_box[1]

        # Keep the label fully inside the frame: shift left when the box sits
        # near the right edge, and drop below the box when it touches the top.
        label_x = min(max(0.0, x1), max(0.0, annotated.width - text_w - 6))
        label_y = y1 - text_h - 4
        if label_y < 0:
            label_y = min(y2 + 2, annotated.height - text_h - 4)

        draw.rectangle(
            [label_x, label_y, label_x + text_w + 6, label_y + text_h + 4], fill=colour
        )
        draw.text((label_x + 3, label_y + 2), caption, fill=(255, 255, 255), font=font)

    return annotated


def iter_images(directory: Path, limit: Optional[int] = None) -> List[Path]:
    paths = sorted(
        p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return paths[:limit] if limit else paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--image", type=Path, help="single image to inspect")
    parser.add_argument("--dir", type=Path, help="directory of images to inspect")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-detector", action="store_true")
    parser.add_argument("--no-classifier", action="store_true")
    parser.add_argument(
        "--save-annotated", type=Path, default=None, help="write annotated images here"
    )
    parser.add_argument("--json", type=Path, default=None, help="write results as JSON")
    args = parser.parse_args()

    if not args.image and not args.dir:
        parser.error("provide --image or --dir")

    cfg = load_config(args.config)
    inspector = DefectInspector(cfg)
    if not inspector.has_classifier() and not inspector.has_detector():
        raise SystemExit(
            "No trained models found in models/.\n"
            "Train at least one: `python -m src.train_classifier`"
        )

    paths = [args.image] if args.image else iter_images(args.dir, args.limit)
    if not paths:
        raise SystemExit("No images found to inspect.")

    results: List[InspectionResult] = []
    for path in paths:
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        result = inspector.inspect(
            image,
            image_name=path.name,
            use_classifier=not args.no_classifier,
            use_detector=not args.no_detector,
        )
        results.append(result)

        summary = f"{path.name:<30} {result.verdict:<7}"
        if result.predicted_class:
            summary += f" {result.predicted_class:<16} {result.confidence:.3f}"
        if result.detections:
            summary += f"  boxes={len(result.detections)} severity={result.severity}"
        print(summary)

        if args.save_annotated and result.detections:
            args.save_annotated.mkdir(parents=True, exist_ok=True)
            annotated = draw_detections(image, result.detections, cfg.classes)
            annotated.save(args.save_annotated / f"annotated_{path.name}")

    verdicts = {v: sum(1 for r in results if r.verdict == v) for v in (PASS, FAIL, REVIEW)}
    print(
        f"\n{len(results)} image(s) — "
        + ", ".join(f"{k}: {v}" for k, v in verdicts.items() if v)
    )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump([r.to_dict() for r in results], fh, indent=2)
        print(f"JSON: {args.json}")


if __name__ == "__main__":
    main()
