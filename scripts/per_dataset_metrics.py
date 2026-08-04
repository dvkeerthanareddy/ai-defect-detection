"""Score the classifier separately on each source dataset.

A single blended accuracy hides the question that actually matters when a second
corpus is added: *did adding it damage what already worked?* Reporting one number
for a model trained on two mills' imagery cannot answer that, so this scores each
dataset's classes independently and writes the result alongside the combined
metrics.

Usage
-----
    python scripts/per_dataset_metrics.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_device, load_config  # noqa: E402
from src.datasets import build_inference_transform  # noqa: E402
from src.model import load_checkpoint  # noqa: E402


def classes_per_dataset(cfg) -> Dict[str, List[str]]:
    """Which taxonomy classes each dataset actually contributed.

    Derived from the manifest rather than the config, because a class only counts
    as belonging to a dataset if that dataset really produced images for it.
    """
    manifest = cfg.path("metrics_dir") / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"Manifest not found at {manifest}. Run src.prepare_data first.")

    dataset_dirs = {d["name"]: str(d["dir"]) for d in cfg.datasets}
    owners: Dict[str, set] = defaultdict(set)

    with open(manifest, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for name, directory in dataset_dirs.items():
                if row["image_path"].startswith(directory):
                    owners[name].add(row["class"])
                    break

    return {name: sorted(labels) for name, labels in owners.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    model, classes, image_size, _ = load_checkpoint(
        cfg.path("models_dir") / "classifier.pt", device=device
    )
    transform = build_inference_transform(image_size)

    ownership = classes_per_dataset(cfg)
    split_dir = cfg.path("processed_dir") / args.split

    # Predict once over the whole split, then slice the results per dataset —
    # cheaper and guaranteed consistent with the combined figures.
    targets: List[int] = []
    predictions: List[int] = []
    labels_seen: List[str] = []

    model.eval()
    with torch.no_grad():
        for index, label in enumerate(classes):
            folder = split_dir / label
            if not folder.exists():
                continue
            for path in sorted(folder.glob("*")):
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif"}:
                    continue
                with Image.open(path) as handle:
                    tensor = transform(handle.convert("RGB")).unsqueeze(0).to(device)
                logits = model(tensor)
                predictions.append(int(F.softmax(logits, dim=1).argmax().item()))
                targets.append(index)
                labels_seen.append(label)

    targets_arr = np.array(targets)
    predictions_arr = np.array(predictions)
    labels_arr = np.array(labels_seen)

    report: Dict[str, dict] = {}
    print(f"\n{'dataset':<12}{'classes':>9}{'images':>8}{'accuracy':>10}{'macro F1':>10}")
    print("-" * 49)

    for name, owned in ownership.items():
        mask = np.isin(labels_arr, owned)
        if not mask.any():
            continue
        subset_targets = targets_arr[mask]
        subset_predictions = predictions_arr[mask]

        accuracy = float((subset_targets == subset_predictions).mean())
        # The label set must be restricted to this dataset's own classes. Without
        # `labels=`, sklearn averages over every class appearing in either the
        # targets or the predictions — so a handful of wrong predictions naming the
        # *other* dataset's classes each contribute an F1 of 0 and sink the mean,
        # producing a per-dataset score far below the accuracy on the same rows.
        owned_indices = [classes.index(label) for label in owned]
        macro = f1_score(
            subset_targets,
            subset_predictions,
            labels=owned_indices,
            average="macro",
            zero_division=0,
        )
        report[name] = {
            "classes": len(owned),
            "class_names": owned,
            "images": int(mask.sum()),
            "accuracy": round(accuracy, 4),
            "macro_f1": round(float(macro), 4),
        }
        print(
            f"{name:<12}{len(owned):>9}{int(mask.sum()):>8}"
            f"{accuracy:>10.4f}{macro:>10.4f}"
        )

    combined_accuracy = float((targets_arr == predictions_arr).mean())
    combined_macro = f1_score(
        targets_arr, predictions_arr, average="macro", zero_division=0
    )
    report["combined"] = {
        "classes": len(classes),
        "images": int(len(targets_arr)),
        "accuracy": round(combined_accuracy, 4),
        "macro_f1": round(float(combined_macro), 4),
    }
    print("-" * 49)
    print(
        f"{'combined':<12}{len(classes):>9}{len(targets_arr):>8}"
        f"{combined_accuracy:>10.4f}{combined_macro:>10.4f}"
    )

    # Cross-dataset confusion: a prediction that lands in the *other* dataset's
    # class set is the clearest sign the two corpora are being conflated.
    owner_of = {
        label: name for name, owned in ownership.items() for label in owned
    }
    crossings = 0
    for true_index, predicted_index in zip(targets_arr, predictions_arr):
        if owner_of.get(classes[true_index]) != owner_of.get(classes[predicted_index]):
            crossings += 1
    report["cross_dataset_confusions"] = crossings
    print(
        f"\nPredictions landing in the other dataset's class set: "
        f"{crossings}/{len(targets_arr)} "
        f"({crossings / max(len(targets_arr), 1):.1%})"
    )

    output = cfg.path("metrics_dir") / f"per_dataset_{args.split}_metrics.json"
    with open(output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nWritten to {output}")


if __name__ == "__main__":
    main()
