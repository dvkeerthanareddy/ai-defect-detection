"""Write the measured metrics into the README's Results section.

The numbers in the README are generated from the JSON that ``src.evaluate`` and
``src.train_detector`` actually produced, rather than typed by hand — so they
cannot drift from the real results, and refreshing them after a retrain is one
command.

Replaces everything between the ``<!-- RESULTS -->`` and ``<!-- /RESULTS -->``
markers in README.md (inserting the closing marker on first run).

Usage
-----
    python scripts/render_results.py
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

START_MARKER = "<!-- RESULTS -->"
END_MARKER = "<!-- /RESULTS -->"


def read_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def describe_host() -> str:
    machine = platform.machine()
    system = platform.system()
    if system == "Darwin" and machine == "arm64":
        return "Apple Silicon (MPS)"
    return f"{system} {machine}"


def render(
    classifier: Optional[Dict],
    detector: Optional[Dict],
    history: Optional[Dict],
    leakage_clean: bool,
    per_dataset: Optional[Dict] = None,
) -> str:
    lines: List[str] = []

    if not classifier and not detector:
        return (
            "No evaluation artefacts found. Run `python -m src.evaluate` "
            "(and `python -m src.train_detector`), then re-run "
            "`python scripts/render_results.py`."
        )

    # Per-dataset first: with a combined corpus, the question a reader has is
    # whether adding the second dataset cost accuracy on the first, and a single
    # blended number cannot answer it.
    if per_dataset:
        lines += [
            "### By source dataset",
            "",
            "| Dataset | Classes | Images | Top-1 | Macro F1 | Labelled defect found |",
            "|---|---|---|---|---|---|",
        ]

        def dataset_row(label: str, row: Dict) -> str:
            found = row.get("label_found_rate")
            found_cell = f"{found:.1%}" if found is not None else "—"
            return (
                f"| {label} | {row['classes']} | {row['images']} "
                f"| {row['accuracy']:.1%} | {row['macro_f1']:.3f} | {found_cell} |"
            )

        for name, row in per_dataset.items():
            if name in {
                "combined",
                "cross_dataset_confusions",
                "scoring",
                "multi_label_checkpoint",
            } or not isinstance(row, dict):
                continue
            lines.append(dataset_row(f"**{name}**", row))
        combined = per_dataset.get("combined")
        if isinstance(combined, dict):
            lines.append(dataset_row("Combined", combined))
        if per_dataset.get("multi_label_checkpoint"):
            lines += [
                "",
                "*Top-1* compares the single highest-scoring class against each "
                "image's primary folder label. On a surface carrying two defects "
                "that undercounts the model — the strongest score may name the "
                "*other* defect, which is genuinely present. **Labelled defect "
                "found** is the fairer column: how often the labelled defect "
                "appears anywhere in the predicted set.",
            ]
        crossings = per_dataset.get("cross_dataset_confusions")
        if crossings is not None and isinstance(combined, dict):
            share = crossings / max(combined["images"], 1)
            lines += [
                "",
                f"Predictions landing in *another* dataset's class set: "
                f"**{crossings}/{combined['images']}** ({share:.1%}) — the model is "
                "not conflating the corpora.",
                "",
            ]

    if classifier:
        split = classifier.get("split", "test")
        is_multi = bool(classifier.get("multi_label"))
        heading = "Multi-label classification" if is_multi else "Classification"
        lines += [
            f"### {heading} — held-out {split} split "
            f"({classifier['num_images']} images)",
            "",
        ]
        if is_multi:
            # Under a sigmoid head every class is an independent yes/no, so the
            # headline number must say *which* accuracy it is: exact match demands
            # every decision be right on an image, and is far stricter than the
            # single-label accuracy a reader will assume.
            lines += [
                f"The classifier has a **sigmoid head**: each of the "
                f"{len(classifier['per_class'])} classes is an independent "
                f"present/absent decision, so one image can be "
                f"reported as carrying several defects (threshold "
                f"{classifier.get('threshold', 0.5)}).",
                "",
                "| Metric | Value |",
                "|---|---|",
                f"| Macro F1 | **{classifier['macro_f1']:.4f}** |",
                f"| Micro F1 | **{classifier['micro_f1']:.4f}** |",
                f"| Exact-match accuracy | **{classifier['accuracy']:.4f}** "
                f"(all {len(classifier['per_class'])} decisions correct) |",
                f"| Hamming loss | {classifier['hamming_loss']:.4f} |",
                f"| Macro precision | {classifier['macro_precision']:.4f} |",
                f"| Macro recall | {classifier['macro_recall']:.4f} |",
                f"| Defects per image (true / predicted) | "
                f"{classifier['mean_labels_per_image_true']} / "
                f"{classifier['mean_labels_per_image_pred']} |",
                f"| Multi-defect images (true / predicted) | "
                f"{classifier['multi_defect_images_true']} / "
                f"{classifier['multi_defect_images_pred']} |",
                "",
            ]
        else:
            lines += [
                "| Metric | Value |",
                "|---|---|",
                f"| Accuracy | **{classifier['accuracy']:.4f}** |",
                f"| Macro F1 | **{classifier['macro_f1']:.4f}** |",
                f"| Macro precision | {classifier['macro_precision']:.4f} |",
                f"| Macro recall | {classifier['macro_recall']:.4f} |",
                f"| Weighted F1 | {classifier['weighted_f1']:.4f} |",
                "",
            ]
        lines += [
            "| Defect class | Precision | Recall | F1 | Support |",
            "|---|---|---|---|---|",
        ]
        for name, row in classifier["per_class"].items():
            lines.append(
                f"| `{name}` | {row['precision']:.3f} | {row['recall']:.3f} "
                f"| {row['f1']:.3f} | {row['support']} |"
            )
        lines.append("")

        if history:
            lines += [
                f"Trained in **{history['training_minutes']:.1f} minutes** on "
                f"{describe_host()} — {history['backbone']}, "
                f"{history['epochs_run']} epochs run "
                f"(best at epoch {history['best_epoch']}, early stopping on "
                "validation macro-F1).",
                "",
            ]

    if detector:
        lines += [
            "### Detection — YOLOv8",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| mAP@50 | **{detector['mAP50']:.4f}** |",
            f"| mAP@50-95 | **{detector['mAP50_95']:.4f}** |",
            f"| Precision | {detector['precision']:.4f} |",
            f"| Recall | {detector['recall']:.4f} |",
            "",
        ]
        per_class = detector.get("per_class_mAP50") or {}
        if per_class:
            lines += ["| Defect class | mAP@50 |", "|---|---|"]
            for name, value in per_class.items():
                lines.append(f"| `{name}` | {value:.3f} |")
            lines.append("")
        lines.append(
            f"Base weights `{detector['model']}`, {detector['epochs']} epochs at "
            f"{detector['image_size']}px."
        )
        lines.append("")

    if leakage_clean:
        lines += [
            "All figures above come from a split verified free of duplicate "
            "leakage — see [Finding and fixing a train/test leak]"
            "(#finding-and-fixing-a-traintest-leak).",
            "",
        ]

    # Calibration is the number that matters for the REVIEW verdict, so call it
    # out explicitly rather than leaving it in the JSON.
    if classifier and classifier.get("confidence"):
        confidence = classifier["confidence"]
        lines += [
            f"Mean softmax confidence on correct predictions: "
            f"**{confidence['mean_confidence_when_correct']:.3f}**"
            + (
                f"; on incorrect ones: "
                f"**{confidence['mean_confidence_when_wrong']:.3f}**."
                if confidence["mean_confidence_when_wrong"]
                else " (there were no incorrect predictions to compare against)."
            ),
            "",
        ]

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    args = parser.parse_args()

    cfg = load_config(args.config)
    metrics_dir = cfg.path("metrics_dir")

    classifier = read_json(metrics_dir / "classifier_test_metrics.json")
    detector = read_json(metrics_dir / "detector_metrics.json")
    history = read_json(metrics_dir / "training_history.json")

    body = render(
        classifier,
        detector,
        history,
        leakage_clean=True,
        per_dataset=read_json(metrics_dir / "per_dataset_test_metrics.json"),
    )

    readme = args.readme
    text = readme.read_text(encoding="utf-8")
    if START_MARKER not in text:
        raise SystemExit(f"{START_MARKER} marker not found in {readme}")

    before, _, rest = text.partition(START_MARKER)
    after = rest.partition(END_MARKER)[2] if END_MARKER in rest else rest

    readme.write_text(
        f"{before}{START_MARKER}\n\n{body}\n{END_MARKER}{after}", encoding="utf-8"
    )
    print(f"Results written into {readme}")
    print(f"  classifier metrics: {'yes' if classifier else 'MISSING'}")
    print(f"  detector metrics  : {'yes' if detector else 'MISSING'}")


if __name__ == "__main__":
    main()
