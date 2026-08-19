"""Datasets, augmentation and dataloaders for the classification model."""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, transforms

# ImageNet statistics — required because the backbones are ImageNet-pretrained.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    """Augmentation pipeline for steel surface images.

    Only geometry and mild photometric jitter are used. Surface defects are
    rotation- and flip-invariant (a scratch is a scratch upside down), so those
    augmentations are safe and effectively multiply the small dataset. Heavy
    colour or blur augmentation is avoided because defect cues live in fine
    texture that blurring would destroy.
    """
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_inference_transform(image_size: int) -> transforms.Compose:
    """Transform used at prediction time — must match validation exactly."""
    return build_transforms(image_size, train=False)


def _make_balanced_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    """Sample under-represented classes more often within each epoch.

    NEU-DET is close to balanced, but this keeps training stable if a class is
    partially missing or if the user swaps in their own factory images.
    """
    labels = [label for _, label in dataset.samples]
    counts = torch.bincount(torch.tensor(labels), minlength=len(dataset.classes))
    # Guard against divide-by-zero for classes absent from this split.
    class_weights = 1.0 / counts.clamp(min=1).float()
    sample_weights = [class_weights[label].item() for label in labels]
    return WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True
    )


def build_dataloaders(
    processed_dir: Path,
    image_size: int,
    batch_size: int,
    num_workers: int = 2,
    balanced_sampling: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Create train/val/test dataloaders from ``processed_dir``.

    Expects the layout produced by ``src.prepare_data``::

        processed_dir/train/<class>/*.jpg
        processed_dir/val/<class>/*.jpg
        processed_dir/test/<class>/*.jpg
    """
    splits = {}
    for split in ("train", "val", "test"):
        split_dir = processed_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Missing split directory {split_dir}. "
                "Run `python -m src.prepare_data` first."
            )
        splits[split] = datasets.ImageFolder(
            split_dir, transform=build_transforms(image_size, train=(split == "train"))
        )

    train_set, val_set, test_set = splits["train"], splits["val"], splits["test"]

    # ImageFolder derives classes from folder names; all splits must agree or
    # label ids would mean different things across splits.
    if not (train_set.classes == val_set.classes == test_set.classes):
        raise ValueError(
            "Class folders differ between splits:\n"
            f"  train: {train_set.classes}\n  val:   {val_set.classes}\n"
            f"  test:  {test_set.classes}"
        )

    sampler = _make_balanced_sampler(train_set) if balanced_sampling else None
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, test_loader, train_set.classes


# ---------------------------------------------------------------------------
# Multi-label
# ---------------------------------------------------------------------------


def _normalise_label(text: str) -> str:
    return text.lower().replace("-", "").replace("_", "").replace(" ", "")


def build_label_lookup(classes: List[str], datasets: List[dict]) -> Dict[str, int]:
    """Map every spelling a dataset uses onto a class index.

    Same normalisation and alias handling as the split and YOLO conversion, so a
    VOC ``<name>`` written in one dataset's vocabulary resolves to the shared
    index rather than being dropped.
    """
    lookup = {_normalise_label(name): index for index, name in enumerate(classes)}
    for dataset in datasets:
        for source, target in (dataset.get("aliases") or {}).items():
            if target in classes:
                lookup[_normalise_label(str(source))] = classes.index(target)
    return lookup


class MultiLabelDefectDataset(Dataset):
    """Images with a multi-hot target of every defect class present.

    Targets come from the Pascal VOC annotations rather than the folder name:
    ~15% of images in this corpus carry more than one distinct defect class, and
    the folder only records the dominant one. Training against the folder label
    therefore teaches the model that a plate with a punching hole *and* a weld
    line is only one of the two.

    Images without a usable annotation fall back to a single positive for their
    folder class, so nothing is silently dropped from training.
    """

    def __init__(
        self,
        rows: List[Dict[str, str]],
        classes: List[str],
        label_lookup: Dict[str, int],
        transform,
    ) -> None:
        self.rows = rows
        self.classes = classes
        self.lookup = label_lookup
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def _targets_for(self, row: Dict[str, str]) -> torch.Tensor:
        target = torch.zeros(len(self.classes), dtype=torch.float32)
        annotation = row.get("annotation_path") or ""

        if annotation and Path(annotation).exists():
            try:
                root = ET.parse(annotation).getroot()
            except ET.ParseError:
                root = None
            if root is not None:
                for obj in root.findall("object"):
                    name = (obj.findtext("name") or "").strip()
                    index = self.lookup.get(_normalise_label(name))
                    if index is not None:
                        target[index] = 1.0

        # No annotation, unparseable, or no recognised object: fall back to the
        # folder label so the image still contributes a positive example.
        if target.sum() == 0 and row["class"] in self.classes:
            target[self.classes.index(row["class"])] = 1.0
        return target

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(row["image_path"]) as handle:
            image = self.transform(handle.convert("RGB"))
        return image, self._targets_for(row)


def build_multilabel_dataloaders(
    manifest_path: Path,
    classes: List[str],
    datasets: List[dict],
    image_size: int,
    batch_size: int,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Train/val/test loaders over the manifest, with multi-hot targets.

    Reads the same manifest the single-label path uses, so both share one
    leak-free split.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run `python -m src.prepare_data`."
        )

    with open(manifest_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    lookup = build_label_lookup(classes, datasets)
    by_split: Dict[str, List[Dict[str, str]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        if row["split"] in by_split:
            by_split[row["split"]].append(row)

    loaders = []
    for split in ("train", "val", "test"):
        dataset = MultiLabelDefectDataset(
            by_split[split],
            classes,
            lookup,
            build_transforms(image_size, train=(split == "train")),
        )
        loaders.append(
            DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split == "train"),
                num_workers=num_workers,
                pin_memory=False,
            )
        )
    return loaders[0], loaders[1], loaders[2], classes
