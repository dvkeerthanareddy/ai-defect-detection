"""Bridge between the web layer and the trained models.

The heavy ``DefectInspector`` (ResNet18 + YOLOv8 weights, several hundred MB of
resident tensors) is loaded once per process and reused. Loading it per request
would add seconds of latency and exhaust memory under concurrency.

Inference is CPU/GPU-bound and torch releases the GIL, but two requests hitting
the same model object concurrently can still interleave badly on MPS, so calls
are serialised with a lock. For a single-plant deployment that is the right
trade-off; a busier line would move inference to a worker queue.
"""

from __future__ import annotations

import io
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import BinaryIO, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from src.config import load_config
from src.predict import DefectInspector, InspectionResult, draw_detections
from web.config import settings

_inspector: Optional[DefectInspector] = None
_inspector_lock = threading.Lock()
_inference_lock = threading.Lock()


class ImageRejected(Exception):
    """Raised when an upload is not a usable image."""


def _open_image(source: BinaryIO) -> Image.Image:
    """Open an image with Pillow, deliberately bypassing Ultralytics' patch.

    Importing ultralytics replaces ``PIL.Image.open`` with a wrapper that, on
    *any* exception, assumes the cause is a missing HEIF plugin and calls
    ``check_requirements("pi-heif")`` — which attempts a **pip install at
    runtime**. That is acceptable in a training script and unacceptable in a web
    server: every malformed upload would trigger an outbound network call and try
    to mutate the environment, and the clean ``UnidentifiedImageError`` we want to
    turn into a 400 arrives as ``ModuleNotFoundError`` instead.

    ``ultralytics.utils.patches`` keeps the original function as ``_image_open``,
    so when ultralytics is loaded we use that; otherwise ``Image.open`` is still
    pristine. Looked up per call rather than at import time because ultralytics is
    itself imported lazily, so the patch may be applied after this module.
    """
    patches = sys.modules.get("ultralytics.utils.patches")
    opener = getattr(patches, "_image_open", None) if patches else None
    return (opener or Image.open)(source)


def get_inspector() -> DefectInspector:
    """Return the process-wide inspector, loading weights on first use."""
    global _inspector
    if _inspector is None:
        with _inspector_lock:
            if _inspector is None:  # re-check inside the lock
                _inspector = DefectInspector(load_config())
    return _inspector


def models_available() -> dict:
    inspector = get_inspector()
    return {
        "classifier": inspector.has_classifier(),
        "detector": inspector.has_detector(),
        "device": inspector.device,
    }


def pipeline_summary() -> dict:
    """Describe the preprocessing and decision settings actually in force.

    Read from the config and the loaded checkpoint rather than hard-coded in a
    template, so the page can never drift from what the pipeline really does.
    """
    inspector = get_inspector()
    inference = inspector.cfg.inference
    classifier = inspector.cfg.classifier

    return {
        "classifier_input": int(classifier["image_size"]),
        "detector_input": int(inspector.cfg.detector["image_size"]),
        "backbone": str(classifier["backbone"]),
        "normalisation": "ImageNet mean/std",
        "high_confidence": float(inference["high_confidence"]),
        "review_confidence": float(inference["review_confidence"]),
        "detector_conf": float(inference["detector_conf_threshold"]),
        "defect_free_class": inference.get("defect_free_class") or None,
        "classes": inspector.cfg.classes,
    }


def validate_upload(filename: str, payload: bytes) -> Image.Image:
    """Check an uploaded file and decode it, or raise ImageRejected.

    The extension is checked for a fast, friendly rejection, but the decision is
    ultimately made by decoding: a file called ``.jpg`` that Pillow cannot parse
    is rejected regardless of its name.
    """
    suffix = Path(filename).suffix.lower()
    # Obvious non-images are refused up front with a clear message. Anything that
    # might be an image — including an unfamiliar or missing extension — falls
    # through to the decode below, which is the real gate.
    definitely_not_images = {
        ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".csv", ".txt",
        ".zip", ".rar", ".7z", ".tar", ".gz", ".exe", ".dll", ".sh", ".bat",
        ".mp4", ".mov", ".avi", ".mkv", ".mp3", ".wav", ".json", ".xml", ".html",
    }
    if suffix in definitely_not_images:
        raise ImageRejected(
            f"{filename}: '{suffix}' is not an image file. "
            "Upload a photograph or scan of the steel surface."
        )
    if not payload:
        raise ImageRejected(f"{filename}: file is empty.")
    if len(payload) > settings.max_upload_bytes:
        raise ImageRejected(
            f"{filename}: {len(payload) / 1e6:.1f} MB exceeds the "
            f"{settings.max_upload_bytes / 1e6:.0f} MB limit."
        )

    try:
        image = _open_image(io.BytesIO(payload))
        image.load()  # force a full decode so truncated files fail here
    except (UnidentifiedImageError, OSError, ValueError, ImportError) as exc:
        # ImportError is included as a belt-and-braces guard: if the unpatched
        # opener cannot be reached and Ultralytics' plugin path runs anyway, a
        # bad upload must still be a clean rejection rather than a 500.
        raise ImageRejected(f"{filename}: not a readable image ({exc}).") from exc

    return image.convert("RGB")


def _storage_extension(image: Image.Image) -> str:
    """Pick a file extension from the image's *actual* decoded format.

    The client-supplied extension is never reused. Besides the path-traversal and
    collision risks, it is not even reliable for writing: an operator can upload a
    perfectly valid JPEG named ``surface.scan``, and asking Pillow to save to that
    name raises "unknown file extension" — a 500 on a legitimate upload.

    Falls back to ``.jpg`` when the format is unrecognised or has no registered
    extension, because the bytes are re-encoded through Pillow in that case anyway.
    """
    fmt = (image.format or "").upper()
    known = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "BMP": ".bmp",
        "TIFF": ".tif",
        "WEBP": ".webp",
        "GIF": ".gif",
        "PPM": ".ppm",
        "TGA": ".tga",
        "ICO": ".ico",
        "JPEG2000": ".jp2",
        "HEIF": ".heic",
        "AVIF": ".avif",
    }
    return known.get(fmt, ".jpg")


def _unique_name(extension: str, suffix: str = "") -> str:
    """Generate a collision-free storage name.

    The client filename never reaches the filesystem: it could contain path
    separators, collide with another operator's upload, or carry an extension
    Pillow cannot write.
    """
    return f"{uuid.uuid4().hex}{suffix}{extension}"


def run_inspection(
    filename: str,
    payload: bytes,
    conf_threshold: Optional[float] = None,
) -> Tuple[InspectionResult, str, Optional[str], float]:
    """Inspect one uploaded image and persist both the original and the overlay.

    Returns ``(result, stored_filename, annotated_filename, latency_ms)``.
    """
    image = validate_upload(filename, payload)
    inspector = get_inspector()
    settings.ensure_directories()

    # Persist the original bytes verbatim where the format allows it: this is the
    # evidence a quality record is built on, and re-encoding it would quietly
    # change the pixels an auditor later inspects. Only formats Pillow cannot hand
    # back unchanged get re-encoded to JPEG.
    extension = _storage_extension(image)
    stored_filename = _unique_name(extension)
    destination = settings.upload_dir / stored_filename
    try:
        destination.write_bytes(payload)
    except OSError:
        image.save(destination, format="JPEG", quality=92)

    started = time.perf_counter()
    with _inference_lock:
        result = inspector.inspect(
            image,
            image_name=filename,
            use_classifier=inspector.has_classifier(),
            use_detector=inspector.has_detector(),
            conf_threshold=conf_threshold,
        )
    latency_ms = (time.perf_counter() - started) * 1000

    annotated_filename: Optional[str] = None
    if result.detections:
        annotated_filename = _unique_name(".jpg", suffix="_annotated")
        overlay = draw_detections(image, result.detections, inspector.cfg.classes)
        overlay.save(
            settings.annotated_dir / annotated_filename, format="JPEG", quality=92
        )

    return result, stored_filename, annotated_filename, latency_ms
