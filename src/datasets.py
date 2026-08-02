"""Datasets, augmentation and dataloaders for the classification model."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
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
