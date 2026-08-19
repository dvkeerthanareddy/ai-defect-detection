"""Classification model construction and checkpoint I/O.

Checkpoints store the class list and backbone name alongside the weights, so
inference code never has to guess how a model was built.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torchvision import models

# Backbone name -> (constructor, attribute holding the final linear layer)
SUPPORTED_BACKBONES = {
    "resnet18": (models.resnet18, "fc"),
    "resnet34": (models.resnet34, "fc"),
    "resnet50": (models.resnet50, "fc"),
    "efficientnet_b0": (models.efficientnet_b0, "classifier"),
    "mobilenet_v3_small": (models.mobilenet_v3_small, "classifier"),
}


def build_classifier(
    backbone: str, num_classes: int, pretrained: bool = True
) -> nn.Module:
    """Build a transfer-learning classifier with a fresh head.

    The ImageNet head is replaced by a ``num_classes``-way linear layer; every
    other weight starts from the pretrained checkpoint. NEU-DET has only ~1800
    images, far too few to train a CNN from scratch, so pretrained features do
    most of the work here.
    """
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone {backbone!r}. "
            f"Choose from: {', '.join(sorted(SUPPORTED_BACKBONES))}"
        )

    constructor, head_attr = SUPPORTED_BACKBONES[backbone]
    weights = "DEFAULT" if pretrained else None
    model = constructor(weights=weights)

    head = getattr(model, head_attr)
    if isinstance(head, nn.Sequential):
        # efficientnet / mobilenet wrap the classifier in a Sequential whose
        # last module is the Linear we need to swap.
        *stem, final = list(head)
        if not isinstance(final, nn.Linear):
            raise TypeError(f"Expected Linear head, found {type(final).__name__}")
        setattr(
            model,
            head_attr,
            nn.Sequential(*stem, nn.Linear(final.in_features, num_classes)),
        )
    else:
        setattr(model, head_attr, nn.Linear(head.in_features, num_classes))

    return model


def head_parameter_names(backbone: str) -> str:
    """Return the attribute name of the classification head for a backbone."""
    return SUPPORTED_BACKBONES[backbone][1]


def set_backbone_trainable(model: nn.Module, backbone: str, trainable: bool) -> None:
    """Freeze or unfreeze everything except the classification head.

    Used for two-stage fine-tuning: train only the head first so its random
    weights do not push large gradients through the pretrained features, then
    unfreeze and fine-tune the whole network at a low learning rate.
    """
    head_attr = head_parameter_names(backbone)
    for name, param in model.named_parameters():
        if not name.startswith(head_attr):
            param.requires_grad = trainable


def save_checkpoint(
    path: Path,
    model: nn.Module,
    backbone: str,
    classes: List[str],
    image_size: int,
    metrics: Dict[str, Any] | None = None,
    multi_label: bool = False,
) -> None:
    """Persist weights together with everything inference needs to interpret them.

    ``multi_label`` matters as much as the weights: it decides whether the outputs
    are competing softmax probabilities or independent per-class sigmoids. Reading
    a multi-label checkpoint as single-label would silently return one defect and
    hide the rest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "backbone": backbone,
            "classes": classes,
            "image_size": image_size,
            "multi_label": multi_label,
            "metrics": metrics or {},
        },
        path,
    )


def load_checkpoint(
    path: Path, device: str = "cpu"
) -> Tuple[nn.Module, List[str], int, Dict[str, Any]]:
    """Rebuild a trained model from a checkpoint.

    Returns ``(model, classes, image_size, metrics)``, where ``metrics`` carries
    ``multi_label`` so the caller applies sigmoid or softmax to match how the
    model was trained. Older checkpoints without the key read as single-label.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No classifier checkpoint at {path}. "
            "Train one with `python -m src.train_classifier`."
        )

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    model = build_classifier(
        checkpoint["backbone"], num_classes=len(classes), pretrained=False
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    metrics = dict(checkpoint.get("metrics", {}))
    metrics.setdefault("multi_label", bool(checkpoint.get("multi_label", False)))
    return model, classes, checkpoint["image_size"], metrics
