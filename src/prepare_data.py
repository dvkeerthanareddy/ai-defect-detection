"""Turn the raw NEU-DET download into a clean, split dataset.

The NEU-DET database ships in a few slightly different folder layouts
depending on where it was downloaded from, e.g.::

    NEU-DET/train/images/crazing/crazing_1.jpg
    NEU-DET/IMAGES/crazing_1.jpg
    NEU-DET/crazing/crazing_1.jpg

Rather than hard-coding one of them, this script walks the whole raw
directory and assigns a class to each image using (a) the name of any parent
folder that matches a known class, falling back to (b) the filename prefix
(NEU-DET files are named ``<class>_<n>.jpg``). Pascal VOC annotations are
matched to images by file stem wherever they live.

Outputs
-------
data/processed/<split>/<class>/*.jpg   image folders for the classifier
reports/metrics/manifest.csv           one row per image: path, class, split, annotation

Usage
-----
    python -m src.prepare_data
    python -m src.prepare_data --link      # symlink instead of copy (saves disk)
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.config import Config, load_config, set_seed

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ANNOTATION_EXTENSIONS = {".xml"}


def _normalise(text: str) -> str:
    """Lowercase and strip separators so 'Rolled-In_Scale' == 'rolled-in_scale'."""
    return text.lower().replace("-", "").replace("_", "").replace(" ", "")


def build_class_lookup(classes: List[str]) -> Dict[str, str]:
    """Map normalised spellings of each class to its canonical name."""
    return {_normalise(c): c for c in classes}


def classify_image(path: Path, lookup: Dict[str, str]) -> Optional[str]:
    """Infer an image's defect class from its folder names or filename prefix.

    Parent folders are checked from the closest one outwards, because the
    immediate parent is the most reliable signal. The filename is only used as
    a fallback for flat layouts where every image sits in one directory.
    """
    for parent in path.parents:
        canonical = lookup.get(_normalise(parent.name))
        if canonical:
            return canonical

    # Fallback: longest matching class prefix in the filename. Longest-first
    # matters so that "pitted_surface" is preferred over a shorter partial hit.
    stem = _normalise(path.stem)
    for norm, canonical in sorted(lookup.items(), key=lambda kv: -len(kv[0])):
        if stem.startswith(norm):
            return canonical
    return None


def index_annotations(raw_dir: Path) -> Dict[str, Path]:
    """Index every VOC annotation file in the tree by its file stem."""
    index: Dict[str, Path] = {}
    for path in raw_dir.rglob("*"):
        if path.suffix.lower() in ANNOTATION_EXTENSIONS and path.is_file():
            # First one wins; duplicate stems across splits point at the same image.
            index.setdefault(path.stem, path)
    return index


def discover_images(
    raw_dir: Path,
    classes: List[str],
    aliases: Optional[Dict[str, str]] = None,
    exclude: Optional[List[str]] = None,
) -> Tuple[Dict[str, List[Path]], List[Path]]:
    """Group every image under ``raw_dir`` by inferred class.

    ``aliases`` maps a dataset's own label spelling onto the shared taxonomy, so
    two datasets that both contain "inclusion" collapse into one class instead of
    becoming two near-identical ones. Alias keys are matched with the same
    separator- and case-insensitive normalisation as class names.

    ``exclude`` is a list of glob patterns matched against the path relative to
    ``raw_dir``. Some corpora ship their segmentation masks beside the photographs
    with the same stem and a different extension — MT-Defect stores ``x.jpg`` and
    its mask ``x.png`` in one folder. Both look like images to a file scan, so
    without this the masks are ingested as if they were surfaces: the class counts
    double and the model trains on black-and-white blobs it will never see in
    production.

    Returns the grouping plus any images that could not be assigned a class, so
    the caller can warn instead of silently dropping data.
    """
    lookup = build_class_lookup(classes)
    # Aliases are folded into the same lookup table, so a dataset folder named
    # "welding_line" resolves to the canonical "weld_line" in one step.
    for source, target in (aliases or {}).items():
        if target in classes:
            lookup[_normalise(source)] = target

    grouped: Dict[str, List[Path]] = defaultdict(list)
    unmatched: List[Path] = []

    patterns = list(exclude or [])
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if patterns:
            relative = path.relative_to(raw_dir)
            if any(relative.match(pattern) for pattern in patterns):
                continue
        label = classify_image(path, lookup)
        if label:
            grouped[label].append(path)
        else:
            unmatched.append(path)

    return grouped, unmatched


def discover_all(
    datasets: List[Dict[str, object]], classes: List[str]
) -> Tuple[Dict[str, List[Path]], List[Path], Dict[str, Dict[str, int]]]:
    """Scan every configured dataset and merge the results into one grouping.

    Returns ``(grouped, unmatched, per_dataset_counts)``. The per-dataset counts
    are reported so it is obvious which corpus contributed which classes — a
    combined model whose numbers move should be traceable to the data behind it.
    """
    grouped: Dict[str, List[Path]] = defaultdict(list)
    unmatched: List[Path] = []
    per_dataset: Dict[str, Dict[str, int]] = {}

    for dataset in datasets:
        directory = dataset["dir"]
        name = str(dataset["name"])
        if not Path(directory).exists():
            print(f"  {name}: not present at {directory}, skipped")
            per_dataset[name] = {}
            continue

        found, missed = discover_images(
            Path(directory),
            classes,
            dataset.get("aliases"),  # type: ignore[arg-type]
            dataset.get("exclude"),  # type: ignore[arg-type]
        )
        counts = {label: len(paths) for label, paths in sorted(found.items())}
        per_dataset[name] = counts
        total = sum(counts.values())
        print(
            f"  {name}: {total} image(s) across {len(counts)} class(es)"
            + (f", {len(missed)} unmatched" if missed else "")
        )

        for label, paths in found.items():
            grouped[label].extend(paths)
        unmatched.extend(missed)

    return grouped, unmatched, per_dataset


def average_hash(path: Path, size: int = 16) -> Optional[np.ndarray]:
    """16x16 average hash (aHash) as a 256-bit boolean array.

    Each pixel of the downscaled image is compared against the image mean. Two
    near-identical surfaces produce hashes differing in only a few bits, which
    makes this a cheap way to find duplicates without a pixel-wise comparison of
    every pair at full resolution.
    """
    try:
        with Image.open(path) as handle:
            array = np.asarray(
                handle.convert("L").resize((size, size)), dtype=np.float32
            )
    except Exception:
        return None
    return (array > array.mean()).flatten()


def group_duplicates(
    paths: List[Path], threshold: int
) -> List[List[Path]]:
    """Cluster near-identical images so they can be kept in the same split.

    Union-find over pairs whose average hashes differ by at most ``threshold``
    bits. Transitivity matters: if A~B and B~C, all three must land in the same
    split even when A and C are just outside the threshold.
    """
    ordered = sorted(paths)
    hashes = {path: average_hash(path) for path in ordered}
    usable = [p for p in ordered if hashes[p] is not None]

    parent: Dict[Path, Path] = {path: path for path in ordered}

    def find(path: Path) -> Path:
        while parent[path] != path:
            parent[path] = parent[parent[path]]  # path halving
            path = parent[path]
        return path

    def union(a: Path, b: Path) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    # Stack the hashes into one matrix so each image is compared to the rest with
    # a single vectorised XOR-and-count instead of a Python loop per pair.
    if usable:
        matrix = np.stack([hashes[p] for p in usable])
        for i in range(len(usable) - 1):
            distances = np.count_nonzero(matrix[i] != matrix[i + 1 :], axis=1)
            for offset in np.flatnonzero(distances <= threshold):
                union(usable[i], usable[i + 1 + offset])

    clusters: Dict[Path, List[Path]] = defaultdict(list)
    for path in ordered:
        clusters[find(path)].append(path)
    return list(clusters.values())


def stratified_split(
    grouped: Dict[str, List[Path]],
    ratios: Dict[str, float],
    seed: int,
    group_near_duplicates: bool = False,
    ahash_threshold: int = 4,
) -> Tuple[Dict[Path, str], Dict[str, int]]:
    """Assign each image to train/val/test, splitting *within* each class.

    Splitting per class (rather than over the pooled set) keeps the class balance
    identical across splits, which matters for the small NEU-DET classes where a
    random global split can starve val/test.

    When ``group_near_duplicates`` is set, near-identical images are clustered
    first and whole clusters are assigned together, so no surface appears in both
    train and test. Returns the assignment plus per-class duplicate-cluster
    counts for reporting.
    """
    assignment: Dict[Path, str] = {}
    duplicate_counts: Dict[str, int] = {}
    rng = random.Random(seed)

    for label, paths in grouped.items():
        if group_near_duplicates:
            units = group_duplicates(paths, ahash_threshold)
            duplicate_counts[label] = sum(1 for unit in units if len(unit) > 1)
        else:
            units = [[path] for path in sorted(paths)]
            duplicate_counts[label] = 0

        # Sort by size first so the shuffle is deterministic regardless of the
        # order union-find happened to produce.
        units.sort(key=lambda unit: (-len(unit), str(unit[0])))
        rng.shuffle(units)

        total = len(paths)
        targets = {
            "train": total * ratios["train"],
            "val": total * ratios["val"],
            "test": total * ratios["test"],
        }
        counts = {"train": 0, "val": 0, "test": 0}

        for unit in units:
            # Give the unit to whichever split is furthest below its target, so
            # multi-image clusters cannot overshoot one split and starve another.
            split = max(targets, key=lambda name: targets[name] - counts[name])
            counts[split] += len(unit)
            for path in unit:
                assignment[path] = split

    return assignment, duplicate_counts


def materialise(
    assignment: Dict[Path, str],
    grouped: Dict[str, List[Path]],
    processed_dir: Path,
    use_symlinks: bool,
) -> None:
    """Write the split into ``processed_dir/<split>/<class>/`` image folders."""
    if processed_dir.exists():
        shutil.rmtree(processed_dir)

    label_of = {p: label for label, paths in grouped.items() for p in paths}

    for path, split in assignment.items():
        dest_dir = processed_dir / split / label_of[path]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / path.name

        # Guard against name collisions between the dataset's own subfolders.
        if dest.exists():
            dest = dest_dir / f"{path.stem}_{abs(hash(str(path))) % 10_000}{path.suffix}"

        if use_symlinks:
            dest.symlink_to(path.resolve())
        else:
            shutil.copy2(path, dest)


def write_manifest(
    assignment: Dict[Path, str],
    grouped: Dict[str, List[Path]],
    annotations: Dict[str, Path],
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    label_of = {p: label for label, paths in grouped.items() for p in paths}

    with open(output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_path", "class", "split", "annotation_path"])
        for path in sorted(assignment, key=str):
            annotation = annotations.get(path.stem)
            writer.writerow(
                [
                    str(path),
                    label_of[path],
                    assignment[path],
                    str(annotation) if annotation else "",
                ]
            )


def summarise(
    assignment: Dict[Path, str],
    grouped: Dict[str, List[Path]],
    annotations: Dict[str, Path],
    duplicate_counts: Dict[str, int],
) -> None:
    label_of = {p: label for label, paths in grouped.items() for p in paths}
    table: Dict[str, Counter] = defaultdict(Counter)
    for path, split in assignment.items():
        table[label_of[path]][split] += 1

    with_annotations = sum(1 for p in assignment if p.stem in annotations)

    print(f"\n{'class':<20}{'train':>8}{'val':>8}{'test':>8}{'total':>8}{'dup grp':>9}")
    print("-" * 61)
    for label in sorted(table):
        counts = table[label]
        total = sum(counts.values())
        print(
            f"{label:<20}{counts['train']:>8}{counts['val']:>8}"
            f"{counts['test']:>8}{total:>8}{duplicate_counts.get(label, 0):>9}"
        )
    print("-" * 61)
    totals = Counter()
    for counts in table.values():
        totals.update(counts)
    grand = sum(totals.values())
    print(
        f"{'TOTAL':<20}{totals['train']:>8}{totals['val']:>8}"
        f"{totals['test']:>8}{grand:>8}{sum(duplicate_counts.values()):>9}"
    )
    print(f"\nImages with bounding-box annotations: {with_annotations}/{grand}")
    if sum(duplicate_counts.values()):
        print(
            f"Near-duplicate clusters kept within a single split: "
            f"{sum(duplicate_counts.values())} "
            "(verify with `python scripts/check_leakage.py`)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument(
        "--link",
        action="store_true",
        help="symlink images instead of copying them (saves disk space)",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="split per image instead of grouping near-duplicates (leaks; for comparison only)",
    )
    args = parser.parse_args()

    cfg: Config = load_config(args.config)
    set_seed(cfg.seed)

    datasets = cfg.datasets
    if not any(Path(d["dir"]).exists() for d in datasets):
        listed = "\n  ".join(f"{d['name']}: {d['dir']}" for d in datasets)
        raise SystemExit(
            f"No configured dataset was found:\n  {listed}\n"
            "Run `python scripts/download_dataset.py` first (see README)."
        )

    print(f"Scanning {len(datasets)} dataset(s) ...")
    grouped, unmatched, per_dataset = discover_all(datasets, cfg.classes)
    if not grouped:
        raise SystemExit(
            "No images matched any known class. Check that the download "
            f"extracted correctly and that classes in config.yaml match the data."
        )
    if unmatched:
        print(f"Warning: {len(unmatched)} image(s) had no recognisable class, skipped.")
        for path in unmatched[:5]:
            print(f"  - {path}")

    # Annotations are indexed across every dataset directory, since each ships its
    # own XML tree.
    annotations: Dict[str, Path] = {}
    for dataset in datasets:
        if Path(dataset["dir"]).exists():
            annotations.update(index_annotations(Path(dataset["dir"])))

    group_duplicates_enabled = bool(
        cfg.split.get("group_near_duplicates", False) and not args.no_dedupe
    )
    if group_duplicates_enabled:
        print("Grouping near-duplicate images so they stay within one split ...")

    assignment, duplicate_counts = stratified_split(
        grouped,
        cfg.split,
        cfg.seed,
        group_near_duplicates=group_duplicates_enabled,
        ahash_threshold=int(cfg.split.get("ahash_threshold", 4)),
    )

    processed_dir = cfg.path("processed_dir")
    materialise(assignment, grouped, processed_dir, args.link)
    write_manifest(
        assignment, grouped, annotations, cfg.path("metrics_dir") / "manifest.csv"
    )

    summarise(assignment, grouped, annotations, duplicate_counts)

    if len(per_dataset) > 1:
        print("\nContribution by dataset:")
        for name, counts in per_dataset.items():
            total = sum(counts.values())
            print(f"  {name:<12}{total:>6} image(s)  {len(counts)} class(es)")
    print(f"\nClassification folders: {processed_dir}")
    print(f"Manifest: {cfg.path('metrics_dir') / 'manifest.csv'}")


if __name__ == "__main__":
    main()
