"""Evaluate the trained classifier on the held-out test split.

Produces the numbers and figures quoted in the README:

* accuracy, macro / weighted precision-recall-F1
* per-class precision, recall, F1, support
* a normalised confusion matrix (``reports/figures/confusion_matrix.png``)
* training-curve plot (``reports/figures/training_curves.png``)
* the most confident mistakes, which is where a real inspection line would
  need a human review step

Usage
-----
    python -m src.evaluate
    python -m src.evaluate --split val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from src.config import Config, get_device, load_config
from src.datasets import build_transforms
from src.model import load_checkpoint

# Matplotlib must not try to open a window on a headless machine.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402


def collect_predictions(
    model: torch.nn.Module, loader: DataLoader, device: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the model over a loader, returning targets, predictions, probabilities."""
    targets: List[int] = []
    predictions: List[int] = []
    probabilities: List[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="evaluating", ncols=88, leave=False):
            logits = model(images.to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()
            probabilities.append(probs)
            predictions.extend(probs.argmax(axis=1).tolist())
            targets.extend(labels.tolist())

    return np.array(targets), np.array(predictions), np.concatenate(probabilities)


def plot_confusion_matrix(
    matrix: np.ndarray, classes: List[str], output: Path, normalise: bool = True
) -> None:
    data = matrix.astype(float)
    if normalise:
        # Row-normalise: each row shows how a true class was distributed, which
        # is the view that answers "what does the model confuse this with?".
        row_sums = data.sum(axis=1, keepdims=True)
        data = np.divide(data, row_sums, out=np.zeros_like(data), where=row_sums != 0)

    output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8.5, 7))
    sns.heatmap(
        data,
        annot=True,
        fmt=".2f" if normalise else "d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        vmin=0,
        vmax=1 if normalise else None,
        cbar_kws={"label": "fraction of true class" if normalise else "count"},
    )
    plt.title("Defect classification — confusion matrix (test split)")
    plt.xlabel("Predicted defect")
    plt.ylabel("True defect")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()


def plot_training_curves(history_path: Path, output: Path) -> None:
    if not history_path.exists():
        return
    with open(history_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    history = payload.get("history", [])
    if not history:
        return

    epochs = [row["epoch"] for row in history]
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_loss, ax_score) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_loss.plot(epochs, [r["train_loss"] for r in history], label="train")
    ax_loss.plot(epochs, [r["val_loss"] for r in history], label="validation")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("epoch")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_score.plot(epochs, [r["train_accuracy"] for r in history], label="train acc")
    ax_score.plot(epochs, [r["val_accuracy"] for r in history], label="val acc")
    ax_score.plot(
        epochs, [r["val_macro_f1"] for r in history], label="val macro-F1", linestyle="--"
    )
    ax_score.set_title("Accuracy / F1")
    ax_score.set_xlabel("epoch")
    ax_score.set_ylim(0, 1.02)
    ax_score.legend()
    ax_score.grid(alpha=0.3)

    fig.suptitle(f"Training history — {payload.get('backbone', 'classifier')}")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def top_confident_errors(
    dataset: datasets.ImageFolder,
    targets: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    classes: List[str],
    limit: int = 10,
) -> List[Dict[str, object]]:
    """Mistakes the model was most sure about — the highest-risk failures."""
    wrong = np.flatnonzero(targets != predictions)
    if wrong.size == 0:
        return []
    confidence = probabilities[wrong, predictions[wrong]]
    ordered = wrong[np.argsort(-confidence)][:limit]
    return [
        {
            "image": Path(dataset.samples[i][0]).name,
            "true": classes[targets[i]],
            "predicted": classes[predictions[i]],
            "confidence": round(float(probabilities[i, predictions[i]]), 4),
        }
        for i in ordered
    ]


def evaluate_multilabel(cfg: Config, split: str, threshold: float) -> Dict[str, object]:
    """Score a sigmoid-head checkpoint against multi-hot targets.

    Reported separately from the single-label path because the numbers are not
    comparable. "Accuracy" here is **exact match** — every class on the surface
    predicted correctly — which is far harsher than single-label accuracy, so
    quoting the two side by side without saying which is which would mislead.
    """
    from sklearn.metrics import (
        hamming_loss,
        precision_recall_fscore_support,
    )

    from src.datasets import build_multilabel_dataloaders

    device = get_device()
    model, classes, image_size, train_metrics = load_checkpoint(
        cfg.path("models_dir") / "classifier.pt", device=device
    )

    _, _, test_loader, _ = build_multilabel_dataloaders(
        manifest_path=cfg.path("metrics_dir") / "manifest.csv",
        classes=classes,
        datasets=cfg.datasets,
        image_size=image_size,
        batch_size=32,
        num_workers=2,
    )

    predictions, targets = [], []
    model.eval()
    with torch.no_grad():
        for images, batch_targets in tqdm(
            test_loader, desc="evaluating", ncols=88, leave=False
        ):
            probabilities = torch.sigmoid(model(images.to(device))).cpu().numpy()
            predictions.append((probabilities >= threshold).astype(int))
            targets.append(batch_targets.int().numpy())

    predicted = np.concatenate(predictions)
    actual = np.concatenate(targets)

    macro = precision_recall_fscore_support(
        actual, predicted, average="macro", zero_division=0
    )
    micro = precision_recall_fscore_support(
        actual, predicted, average="micro", zero_division=0
    )
    per_class_pr = precision_recall_fscore_support(
        actual, predicted, average=None, zero_division=0
    )

    exact_match = float((predicted == actual).all(axis=1).mean())
    results: Dict[str, object] = {
        "split": split,
        "multi_label": True,
        "threshold": threshold,
        "num_images": int(len(actual)),
        # Named "accuracy" for the same key shape as the single-label report, but
        # it is exact-match subset accuracy — see the docstring.
        "accuracy": round(exact_match, 4),
        "exact_match_accuracy": round(exact_match, 4),
        "hamming_loss": round(float(hamming_loss(actual, predicted)), 4),
        "macro_precision": round(float(macro[0]), 4),
        "macro_recall": round(float(macro[1]), 4),
        "macro_f1": round(float(macro[2]), 4),
        "micro_f1": round(float(micro[2]), 4),
        "weighted_f1": round(
            float(
                precision_recall_fscore_support(
                    actual, predicted, average="weighted", zero_division=0
                )[2]
            ),
            4,
        ),
        "mean_labels_per_image_true": round(float(actual.sum(axis=1).mean()), 3),
        "mean_labels_per_image_pred": round(float(predicted.sum(axis=1).mean()), 3),
        "multi_defect_images_true": int((actual.sum(axis=1) > 1).sum()),
        "multi_defect_images_pred": int((predicted.sum(axis=1) > 1).sum()),
        "per_class": {
            name: {
                "precision": round(float(per_class_pr[0][i]), 4),
                "recall": round(float(per_class_pr[1][i]), 4),
                "f1": round(float(per_class_pr[2][i]), 4),
                "support": int(per_class_pr[3][i]),
            }
            for i, name in enumerate(classes)
        },
        "checkpoint_val_metrics": train_metrics,
    }

    print(f"\n{'=' * 62}\nMULTI-LABEL TEST RESULTS ({split}, {len(actual)} images)\n{'=' * 62}")
    print(f"Macro F1            : {macro[2]:.4f}")
    print(f"Micro F1            : {micro[2]:.4f}")
    print(f"Exact-match accuracy: {exact_match:.4f}  (every class right)")
    print(f"Hamming loss        : {results['hamming_loss']}")
    print(
        f"Labels per image    : {results['mean_labels_per_image_true']} true, "
        f"{results['mean_labels_per_image_pred']} predicted"
    )
    print(
        f"Multi-defect images : {results['multi_defect_images_true']} true, "
        f"{results['multi_defect_images_pred']} predicted"
    )
    print(f"\n{'class':<20}{'precision':>11}{'recall':>9}{'f1':>9}{'support':>9}")
    print("-" * 58)
    for name in classes:
        row = results["per_class"][name]
        print(
            f"{name:<20}{row['precision']:>11.3f}{row['recall']:>9.3f}"
            f"{row['f1']:>9.3f}{row['support']:>9}"
        )

    metrics_path = cfg.path("metrics_dir") / f"classifier_{split}_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nMetrics : {metrics_path}")
    return results


def evaluate(cfg: Config, split: str) -> Dict[str, object]:
    device = get_device()
    model, classes, image_size, train_metrics = load_checkpoint(
        cfg.path("models_dir") / "classifier.pt", device=device
    )

    # A sigmoid checkpoint scored with argmax would silently report only the
    # strongest class and call every co-occurring defect a miss, so the mode is
    # taken from the checkpoint rather than assumed.
    if train_metrics.get("multi_label"):
        return evaluate_multilabel(
            cfg, split, float(cfg.inference.get("multi_label_threshold", 0.5))
        )

    split_dir = cfg.path("processed_dir") / split
    if not split_dir.exists():
        raise SystemExit(f"Split directory not found: {split_dir}")

    dataset = datasets.ImageFolder(
        split_dir, transform=build_transforms(image_size, train=False)
    )
    if dataset.classes != classes:
        raise SystemExit(
            "Class mismatch between checkpoint and data.\n"
            f"  checkpoint: {classes}\n  data:       {dataset.classes}"
        )

    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    targets, predictions, probabilities = collect_predictions(model, loader, device)

    accuracy = float((targets == predictions).mean())
    macro = precision_recall_fscore_support(
        targets, predictions, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        targets, predictions, average="weighted", zero_division=0
    )
    per_class = classification_report(
        targets,
        predictions,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=range(len(classes)))

    # Mean confidence assigned to the winning class, split by correctness — a
    # well-calibrated model is noticeably less confident when it is wrong.
    winning_confidence = probabilities.max(axis=1)
    correct_mask = targets == predictions
    confidence_summary = {
        "mean_confidence_when_correct": round(
            float(winning_confidence[correct_mask].mean()) if correct_mask.any() else 0.0,
            4,
        ),
        "mean_confidence_when_wrong": round(
            float(winning_confidence[~correct_mask].mean())
            if (~correct_mask).any()
            else 0.0,
            4,
        ),
    }

    results: Dict[str, object] = {
        "split": split,
        "num_images": int(len(dataset)),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(macro[0]), 4),
        "macro_recall": round(float(macro[1]), 4),
        "macro_f1": round(float(macro[2]), 4),
        "weighted_f1": round(float(weighted[2]), 4),
        "per_class": {
            name: {
                "precision": round(per_class[name]["precision"], 4),
                "recall": round(per_class[name]["recall"], 4),
                "f1": round(per_class[name]["f1-score"], 4),
                "support": int(per_class[name]["support"]),
            }
            for name in classes
        },
        "confusion_matrix": matrix.tolist(),
        "confidence": confidence_summary,
        "most_confident_errors": top_confident_errors(
            dataset, targets, predictions, probabilities, classes
        ),
        "checkpoint_val_metrics": train_metrics,
    }

    # ---- console report ---------------------------------------------------
    print(f"\n{'=' * 62}\nTEST RESULTS ({split} split, {len(dataset)} images)\n{'=' * 62}")
    print(f"Accuracy      : {accuracy:.4f}")
    print(f"Macro F1      : {macro[2]:.4f}")
    print(f"Weighted F1   : {weighted[2]:.4f}")
    print(f"\n{'class':<20}{'precision':>11}{'recall':>9}{'f1':>9}{'support':>9}")
    print("-" * 58)
    for name in classes:
        row = results["per_class"][name]  # type: ignore[index]
        print(
            f"{name:<20}{row['precision']:>11.3f}{row['recall']:>9.3f}"
            f"{row['f1']:>9.3f}{row['support']:>9}"
        )
    print("-" * 58)
    print(
        f"Confidence — correct: {confidence_summary['mean_confidence_when_correct']:.3f}"
        f" | wrong: {confidence_summary['mean_confidence_when_wrong']:.3f}"
    )

    if results["most_confident_errors"]:
        print("\nMost confident mistakes:")
        for err in results["most_confident_errors"][:5]:  # type: ignore[index]
            print(
                f"  {err['image']:<28} true={err['true']:<16}"
                f" pred={err['predicted']:<16} conf={err['confidence']:.3f}"
            )

    # ---- artefacts --------------------------------------------------------
    figures_dir = cfg.path("figures_dir")
    plot_confusion_matrix(matrix, classes, figures_dir / "confusion_matrix.png")
    plot_training_curves(
        cfg.path("metrics_dir") / "training_history.json",
        figures_dir / "training_curves.png",
    )

    metrics_path = cfg.path("metrics_dir") / f"classifier_{split}_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\nMetrics : {metrics_path}")
    print(f"Figures : {figures_dir}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--split", default="test", choices=["train", "val", "test"], help="split to score"
    )
    args = parser.parse_args()
    evaluate(load_config(args.config), args.split)


if __name__ == "__main__":
    main()
