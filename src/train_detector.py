"""Fine-tune YOLOv8 to localise surface defects with bounding boxes.

The classifier answers "is this plate defective, and how?"; the detector answers
"*where* on the plate, and how many?". On a real line the second question is the
one that matters — an operator needs to see the defect marked on the strip, and
box counts feed the severity/scrap decision.

Training starts from COCO-pretrained YOLOv8 weights. Ultralytics writes results
to ``runs/detect/<name>/``; the best weights are copied to ``models/detector.pt``
so the Streamlit app has one stable path to load.

Usage
-----
    python -m src.train_detector
    python -m src.train_detector --epochs 10 --model yolov8s.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict

from src.config import Config, get_device, load_config, set_seed


def resolve_device() -> str | int:
    """Map our device string to what Ultralytics expects.

    Ultralytics wants ``0`` for the first CUDA GPU, or the strings
    ``"mps"`` / ``"cpu"``.
    """
    device = get_device()
    return 0 if device == "cuda" else device


def train(cfg: Config, overrides: Dict[str, object], resume: bool = False) -> Path | None:
    from ultralytics import YOLO

    set_seed(cfg.seed)
    params = {**cfg.detector, **{k: v for k, v in overrides.items() if v is not None}}

    data_yaml = cfg.path("yolo_dir") / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(
            f"{data_yaml} not found.\n"
            "Run `python -m src.prepare_data` then `python -m src.prepare_yolo` first."
        )

    device = resolve_device()
    run_dir = cfg.path("reports_dir") / "yolo_runs" / "defect_detector"
    last_weights = run_dir / "weights" / "last.pt"

    # Detector training takes hours on CPU/MPS, so an interrupted run must not
    # have to start over. Resuming loads last.pt and continues at the epoch it
    # stopped on, keeping the same optimiser and LR schedule state.
    if resume:
        if not last_weights.exists():
            raise SystemExit(
                f"--resume given but no checkpoint at {last_weights}.\n"
                "Start a fresh run without --resume."
            )
        print(f"Resuming from {last_weights}")
        model = YOLO(str(last_weights))
        results = model.train(resume=True)
    else:
        print(f"Device: {device}\nBase weights: {params['model']}\nData: {data_yaml}")
        model = YOLO(str(params["model"]))
        results = model.train(
            data=str(data_yaml),
            epochs=int(params["epochs"]),
            imgsz=int(params["image_size"]),
            batch=int(params["batch_size"]),
            patience=int(params["patience"]),
            device=device,
            seed=cfg.seed,
            project=str(cfg.path("reports_dir") / "yolo_runs"),
            name="defect_detector",
            exist_ok=True,
            pretrained=True,
            verbose=True,
            # Surface defects have no canonical "up", so both flips are valid.
            # Mosaic is left on (it is a strong small-dataset regulariser) but
            # vertical flip is enabled beyond the Ultralytics default of 0.
            flipud=0.5,
            fliplr=0.5,
            # Vary the training resolution per batch. The corpus now spans 200px
            # NEU-DET crops and 2048x1000 GC10-DET plates, so one fixed size
            # cannot suit both: a punching hole on a full plate is a few pixels
            # across once downscaled.
            multi_scale=bool(params.get("multi_scale", False)),
            plots=True,
        )

    # Ultralytics stores best.pt inside the run directory; copy it somewhere
    # stable. `save_dir` has moved between releases, so fall back to the trainer
    # rather than losing a finished training run to an AttributeError.
    save_dir = getattr(results, "save_dir", None) or getattr(
        getattr(model, "trainer", None), "save_dir", None
    )
    if save_dir is None:
        print("Warning: could not determine the Ultralytics run directory.")
        return None

    best_weights = Path(save_dir) / "weights" / "best.pt"
    destination = cfg.path("models_dir") / "detector.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if best_weights.exists():
        shutil.copy2(best_weights, destination)
        print(f"\nBest weights copied to {destination}")
    else:
        print(f"\nWarning: expected weights at {best_weights}, not found.")
        return None

    # Score the trained model on the validation split and persist the headline
    # detection metrics next to the classifier's, so the README can compare them.
    metrics = model.val(data=str(data_yaml), device=device, verbose=False)
    summary = {
        "model": str(params["model"]),
        "epochs": int(params["epochs"]),
        "image_size": int(params["image_size"]),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_mAP50": {
            cfg.classes[int(idx)]: round(float(metrics.box.ap50[i]), 4)
            for i, idx in enumerate(metrics.box.ap_class_index)
        },
        "run_dir": str(save_dir),
    }

    metrics_path = cfg.path("metrics_dir") / "detector_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n{'=' * 52}\nDETECTION RESULTS\n{'=' * 52}")
    print(f"mAP@50    : {summary['mAP50']:.4f}")
    print(f"mAP@50-95 : {summary['mAP50_95']:.4f}")
    print(f"Precision : {summary['precision']:.4f}")
    print(f"Recall    : {summary['recall']:.4f}")
    print("\nPer-class mAP@50:")
    for name, value in summary["per_class_mAP50"].items():
        print(f"  {name:<20}{value:>8.4f}")
    print(f"\nMetrics: {metrics_path}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=None, help="base weights, e.g. yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, dest="batch_size", default=None)
    parser.add_argument("--image-size", type=int, dest="image_size", default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted run from its last checkpoint",
    )
    args = parser.parse_args()

    train(
        load_config(args.config),
        {
            "model": args.model,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
        },
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
