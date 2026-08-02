"""Fetch the NEU-DET surface defect dataset into ``data/raw/``.

NEU-DET (Northeastern University, Song & Yan) contains 1 800 grayscale images of
hot-rolled steel strip across six defect classes, 300 per class, with Pascal VOC
bounding-box annotations — which this project needs for the YOLO model.

Sources, tried in this order:

1. ``kaggle-public`` (default) — Kaggle's public dataset download endpoint serves
   this dataset over plain HTTPS with **no credentials** (~28 MB zip, VOC XML
   included). This is undocumented rather than a guaranteed API, hence the
   fallbacks below.
2. ``github`` — a community mirror with the same 1 800 images + VOC XML. Fetched
   with a blobless sparse checkout so the repo's unrelated ~100 MB ONNX file is
   never downloaded.
3. ``kaggle-cli`` — the authenticated Kaggle API, if a token is configured.
4. ``--archive <local.zip>`` / ``--url <link>`` — bring your own copy.

If none works, ``scripts/generate_sample_data.py`` produces synthetic stand-in
data so the pipeline still runs (but do not report metrics from it).

Usage
-----
    python scripts/download_dataset.py
    python scripts/download_dataset.py --source github
    python scripts/download_dataset.py --archive ~/Downloads/neu-det.zip
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402

KAGGLE_SLUG = "kaustubhdikshit/neu-surface-defect-database"
KAGGLE_PUBLIC_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_SLUG}"

GITHUB_REPO = "https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection.git"
GITHUB_DATA_PATHS = [
    "ANNOTATIONS",
    "IMAGES",
    "Validation_Annotations",
    "Validation_Images",
]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

MANUAL_INSTRUCTIONS = f"""
Every automatic source failed. Options:

  A) Download by hand, then point this script at the archive
     https://www.kaggle.com/datasets/{KAGGLE_SLUG}
     python scripts/download_dataset.py --archive ~/Downloads/archive.zip

  B) Kaggle API with a token
     1. Free account at https://www.kaggle.com
     2. Settings -> API -> "Create New Token"
     3. mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/
        chmod 600 ~/.kaggle/kaggle.json
     4. pip install kaggle
     5. python scripts/download_dataset.py --source kaggle-cli

  C) No dataset access right now — generate synthetic stand-in data so the
     pipeline still runs end to end (NOT valid for reported metrics):
     python scripts/generate_sample_data.py
"""


# ---------------------------------------------------------------------------
# Archive handling
# ---------------------------------------------------------------------------


def _is_unsafe(member_name: str) -> bool:
    """Reject absolute paths and ../ escapes before writing anything to disk."""
    parts = Path(member_name).parts
    return Path(member_name).is_absolute() or ".." in parts


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            unsafe = [n for n in zf.namelist() if _is_unsafe(n)]
            if unsafe:
                raise ValueError(f"Refusing unsafe archive member: {unsafe[0]}")
            zf.extractall(destination)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            unsafe = [m.name for m in tf.getmembers() if _is_unsafe(m.name)]
            if unsafe:
                raise ValueError(f"Refusing unsafe archive member: {unsafe[0]}")
            tf.extractall(destination)
    else:
        raise ValueError(f"{archive} is neither a zip nor a tar archive")


def flatten_single_wrapper(directory: Path) -> None:
    """Lift the contents of a lone wrapper folder up one level.

    Archives commonly nest everything inside ``NEU-DET/``, which would leave the
    data one directory deeper than config.yaml expects.
    """
    entries = [p for p in directory.iterdir() if not p.name.startswith(".")]
    if len(entries) != 1 or not entries[0].is_dir():
        return

    wrapper = entries[0]
    for item in list(wrapper.iterdir()):
        target = directory / item.name
        if target.exists():
            return  # would collide; leave the layout alone
        shutil.move(str(item), str(target))
    wrapper.rmdir()
    print(f"  flattened wrapper directory {wrapper.name}/")


def download_url(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")

    # A \r progress bar only makes sense on a terminal; when the output is piped
    # to a file or CI log it would emit thousands of useless lines.
    interactive = sys.stdout.isatty()

    def report(block_count: int, block_size: int, total_size: int) -> None:
        if not interactive:
            return
        downloaded = block_count * block_size
        if total_size > 0:
            percent = min(100.0, downloaded * 100 / total_size)
            print(
                f"\r  {percent:5.1f}%  ({downloaded / 1e6:5.1f} / {total_size / 1e6:.1f} MB)",
                end="",
                flush=True,
            )
        else:
            print(f"\r  {downloaded / 1e6:5.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, destination, reporthook=report)
    size_mb = destination.stat().st_size / 1e6
    print(f"\r  downloaded {size_mb:.1f} MB" + " " * 20)
    return destination


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def try_kaggle_public(raw_dir: Path) -> bool:
    """Kaggle's public dataset endpoint — no credentials required."""
    temp_archive = raw_dir.parent / "neu_det_kaggle.zip"
    try:
        download_url(KAGGLE_PUBLIC_URL, temp_archive)
        extract(temp_archive, raw_dir)
        flatten_single_wrapper(raw_dir)
        return True
    except Exception as exc:
        print(f"  public Kaggle endpoint failed: {exc}")
        shutil.rmtree(raw_dir, ignore_errors=True)
        return False
    finally:
        temp_archive.unlink(missing_ok=True)


def try_github(raw_dir: Path) -> bool:
    """Sparse-checkout the community mirror, pulling only the data folders."""
    if not shutil.which("git"):
        print("  git not found on PATH; skipping GitHub mirror")
        return False

    clone_dir = raw_dir.parent / "_neu_det_github"
    shutil.rmtree(clone_dir, ignore_errors=True)

    commands = [
        # blob:none + no-checkout keeps the 100 MB ONNX blob out of the download.
        ["git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1",
         GITHUB_REPO, str(clone_dir)],
        ["git", "-C", str(clone_dir), "sparse-checkout", "set", *GITHUB_DATA_PATHS],
        ["git", "-C", str(clone_dir), "checkout"],
    ]
    try:
        for command in commands:
            print(f"  $ {' '.join(command[:4])} ...")
            result = subprocess.run(command, capture_output=True, text=True, timeout=900)
            if result.returncode != 0:
                tail = (result.stderr or result.stdout).strip().splitlines()[-1:]
                print(f"  git step failed: {tail}")
                return False

        raw_dir.mkdir(parents=True, exist_ok=True)
        moved = 0
        for name in GITHUB_DATA_PATHS:
            source = clone_dir / name
            if source.exists():
                shutil.move(str(source), str(raw_dir / name))
                moved += 1
        return moved > 0
    except subprocess.TimeoutExpired:
        print("  GitHub clone timed out")
        return False
    finally:
        shutil.rmtree(clone_dir, ignore_errors=True)


def try_kaggle_cli(raw_dir: Path) -> bool:
    """Authenticated Kaggle API, via the CLI or kagglehub."""
    if shutil.which("kaggle"):
        print("Downloading via the Kaggle CLI ...")
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_SLUG,
             "-p", str(raw_dir), "--unzip"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            flatten_single_wrapper(raw_dir)
            return True
        tail = (result.stderr or result.stdout).strip().splitlines()[-1:]
        print(f"  Kaggle CLI failed: {tail}")

    try:
        import kagglehub  # type: ignore

        print("Downloading via kagglehub ...")
        cached = Path(kagglehub.dataset_download(KAGGLE_SLUG))
        raw_dir.mkdir(parents=True, exist_ok=True)
        for item in cached.iterdir():
            target = raw_dir / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
        flatten_single_wrapper(raw_dir)
        return True
    except ImportError:
        print("  kagglehub not installed (pip install kagglehub)")
    except Exception as exc:
        print(f"  kagglehub failed: {exc}")

    return False


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summarise(raw_dir: Path) -> None:
    images = [p for p in raw_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
    annotations = list(raw_dir.rglob("*.xml"))

    print(f"\nDataset at {raw_dir}")
    print(f"  images      : {len(images)}")
    print(f"  annotations : {len(annotations)}")

    if not images:
        print("  WARNING: no images found — check the archive contents.")
        return

    # NEU-DET mirrors are known to misfile a small number of XML files into the
    # wrong split folder (e.g. crazing_240.xml). prepare_data matches annotations
    # to images by file stem across the whole tree, so this is harmless — but
    # report any genuinely unannotated images, since those cannot train the detector.
    image_stems = {p.stem for p in images}
    annotation_stems = {p.stem for p in annotations}
    missing = image_stems - annotation_stems
    orphans = annotation_stems - image_stems

    if missing:
        print(f"  images without annotations : {len(missing)} (classifier-only)")
    if orphans:
        print(f"  annotations without images : {len(orphans)}")
    if not annotations:
        print(
            "  NOTE: no VOC annotations — the classifier will train, but the YOLO\n"
            "        detector needs the NEU-DET detection release."
        )

    print("\nNext: python -m src.prepare_data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--source",
        choices=["auto", "kaggle-public", "github", "kaggle-cli", "url", "archive"],
        default="auto",
        help="where to fetch from (default: try each in turn)",
    )
    parser.add_argument("--url", default=None, help="direct link to a zip/tar archive")
    parser.add_argument("--archive", type=Path, default=None, help="local archive path")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = cfg.path("raw_dir")

    if raw_dir.exists() and any(raw_dir.rglob("*.jpg")) and not args.force:
        print(f"Dataset already present at {raw_dir} (use --force to re-download).")
        summarise(raw_dir)
        return

    # Explicit local/remote archive wins over the source ladder.
    if args.archive:
        archive = Path(args.archive).expanduser()
        if not archive.exists():
            raise SystemExit(f"Archive not found: {archive}")
        print(f"Extracting {archive} ...")
        extract(archive, raw_dir)
        flatten_single_wrapper(raw_dir)
        summarise(raw_dir)
        return

    if args.url:
        temp_archive = raw_dir.parent / "neu_det_download.zip"
        try:
            download_url(args.url, temp_archive)
            extract(temp_archive, raw_dir)
            flatten_single_wrapper(raw_dir)
        finally:
            temp_archive.unlink(missing_ok=True)
        summarise(raw_dir)
        return

    ladder = {
        "kaggle-public": try_kaggle_public,
        "github": try_github,
        "kaggle-cli": try_kaggle_cli,
    }
    order = list(ladder) if args.source == "auto" else [args.source]

    for name in order:
        print(f"\n--- trying source: {name}")
        if ladder[name](raw_dir):
            print(f"  success via {name}")
            summarise(raw_dir)
            return

    print(MANUAL_INSTRUCTIONS)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
