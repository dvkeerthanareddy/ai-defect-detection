"""Audit the prepared splits for train/test leakage.

Why this exists: the first training run of this project scored a perfect 1.000
macro-F1 on the held-out test split. A perfect score is far more often a bug than
a result, so it was worth checking before reporting anything. This script is what
found the cause — NEU-DET contains a small number of duplicate and near-duplicate
surfaces, and a naive per-image split scattered copies of the same surface across
train, val and test.

It checks two levels:

1. **exact duplicates** — identical file bytes (md5)
2. **near duplicates** — 16x16 average-hash (aHash) within a Hamming threshold

Any pair spanning two different splits is leakage: the model effectively sees a
test image during training, so held-out metrics overstate real performance.

``src.prepare_data`` groups near-duplicates and assigns whole groups to one split,
so a run of this script after preparing data should report zero cross-split pairs.
Exit status is 1 if leakage is found, which makes it usable as a CI gate.

Usage
-----
    python scripts/check_leakage.py
    python scripts/check_leakage.py --threshold 6 --show 30
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.prepare_data import average_hash  # noqa: E402


def load_manifest(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise SystemExit(
            f"Manifest not found at {path}. Run `python -m src.prepare_data` first."
        )
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def find_exact_duplicates(
    rows: List[Dict[str, str]]
) -> Tuple[List[List[Dict[str, str]]], List[List[Dict[str, str]]]]:
    """Group rows by md5 of file bytes. Returns (all groups, cross-split groups)."""
    by_digest: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        path = Path(row["image_path"])
        if not path.exists():
            continue
        by_digest[hashlib.md5(path.read_bytes()).hexdigest()].append(row)

    groups = [group for group in by_digest.values() if len(group) > 1]
    cross = [group for group in groups if len({r["split"] for r in group}) > 1]
    return groups, cross


def find_near_duplicates(
    rows: List[Dict[str, str]], threshold: int
) -> Tuple[int, List[Tuple[Dict[str, str], Dict[str, str], int]]]:
    """Compare aHashes within each class. Returns (total pairs, cross-split pairs).

    Comparison is restricted to same-class pairs: a cross-class near-duplicate
    would be a labelling problem rather than a split problem, and the question
    here is specifically whether a surface spans two splits.
    """
    by_class: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_class[row["class"]].append(row)

    total = 0
    cross: List[Tuple[Dict[str, str], Dict[str, str], int]] = []

    for label, group in sorted(by_class.items()):
        hashes = {}
        for row in group:
            digest = average_hash(Path(row["image_path"]))
            if digest is not None:
                hashes[row["image_path"]] = digest

        usable = [row for row in group if row["image_path"] in hashes]
        if len(usable) < 2:
            continue

        # One vectorised comparison per image against all later images.
        matrix = np.stack([hashes[row["image_path"]] for row in usable])
        for i in range(len(usable) - 1):
            distances = np.count_nonzero(matrix[i] != matrix[i + 1 :], axis=1)
            for offset in np.flatnonzero(distances <= threshold):
                a, b = usable[i], usable[i + 1 + offset]
                total += 1
                if a["split"] != b["split"]:
                    cross.append((a, b, int(distances[offset])))

    return total, cross


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="max aHash Hamming distance to count as a duplicate (default: from config)",
    )
    parser.add_argument("--show", type=int, default=15, help="how many pairs to list")
    args = parser.parse_args()

    cfg = load_config(args.config)
    threshold = (
        args.threshold
        if args.threshold is not None
        else int(cfg.split.get("ahash_threshold", 4))
    )

    rows = load_manifest(cfg.path("metrics_dir") / "manifest.csv")
    split_counts = defaultdict(int)
    for row in rows:
        split_counts[row["split"]] += 1
    print(
        f"{len(rows)} images — "
        + ", ".join(f"{k}: {v}" for k, v in sorted(split_counts.items()))
    )

    exact_groups, exact_cross = find_exact_duplicates(rows)
    print(f"\nExact duplicates (md5): {len(exact_groups)} group(s)")
    print(f"  spanning different splits: {len(exact_cross)}")
    for group in exact_cross[: args.show]:
        members = ", ".join(
            f"{Path(r['image_path']).name} [{r['split']}]" for r in group
        )
        print(f"    {members}")

    near_total, near_cross = find_near_duplicates(rows, threshold)
    print(f"\nNear duplicates (aHash Hamming <= {threshold} of 256 bits): {near_total} pair(s)")
    print(f"  spanning different splits: {len(near_cross)}")
    for a, b, distance in near_cross[: args.show]:
        print(
            f"    {Path(a['image_path']).name} [{a['split']}] <-> "
            f"{Path(b['image_path']).name} [{b['split']}]  "
            f"distance={distance}  class={a['class']}"
        )

    print("\n" + "=" * 64)
    if not exact_cross and not near_cross:
        print("PASS — no duplicate surface spans two splits.")
        print(
            f"({len(exact_groups)} exact and {near_total} near-duplicate pair(s) exist "
            "in the dataset,\nbut every one of them was kept inside a single split.)"
        )
        return

    print("FAIL — leakage detected. Held-out metrics would be inflated.")
    print(
        "Fix: ensure `split.group_near_duplicates: true` in configs/config.yaml,\n"
        "then re-run `python -m src.prepare_data`."
    )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
