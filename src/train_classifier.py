"""Train the defect classification CNN.

Two-stage transfer learning:

1. **Warm-up** — the pretrained backbone is frozen and only the new head is
   trained, so the randomly-initialised head does not corrupt good features
   with large early gradients.
2. **Fine-tune** — the whole network is unfrozen and trained at a reduced
   learning rate.

The best epoch by validation macro-F1 is kept (macro-F1 rather than accuracy so
a collapse onto the majority class cannot look like progress).

Usage
-----
    python -m src.train_classifier
    python -m src.train_classifier --epochs 5 --backbone resnet50
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.config import Config, get_device, load_config, set_seed
from src.datasets import build_dataloaders
from src.model import build_classifier, save_checkpoint, set_backbone_trainable


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
    optimiser: torch.optim.Optimizer | None = None,
    description: str = "",
) -> Tuple[float, float, float]:
    """Run one pass over ``loader``. Trains when ``optimiser`` is given.

    Returns ``(mean_loss, accuracy, macro_f1)``.
    """
    is_training = optimiser is not None
    model.train(is_training)

    total_loss = 0.0
    all_predictions: List[int] = []
    all_targets: List[int] = []

    progress = tqdm(loader, desc=description, leave=False, ncols=88)
    for images, targets in progress:
        images, targets = images.to(device), targets.to(device)

        with torch.set_grad_enabled(is_training):
            logits = model(images)
            loss = criterion(logits, targets)

        if is_training:
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()

        total_loss += loss.item() * images.size(0)
        all_predictions.extend(logits.argmax(dim=1).cpu().tolist())
        all_targets.extend(targets.cpu().tolist())
        progress.set_postfix(loss=f"{loss.item():.3f}")

    n = max(len(all_targets), 1)
    accuracy = float(np.mean(np.array(all_predictions) == np.array(all_targets)))
    macro_f1 = f1_score(all_targets, all_predictions, average="macro", zero_division=0)
    return total_loss / n, accuracy, macro_f1


def train(cfg: Config, overrides: Dict[str, object]) -> Path:
    set_seed(cfg.seed)
    device = get_device()
    params = {**cfg.classifier, **{k: v for k, v in overrides.items() if v is not None}}

    print(f"Device: {device}")
    print(f"Backbone: {params['backbone']} | epochs: {params['epochs']}")

    train_loader, val_loader, test_loader, classes = build_dataloaders(
        processed_dir=cfg.path("processed_dir"),
        image_size=int(params["image_size"]),
        batch_size=int(params["batch_size"]),
        num_workers=int(params["num_workers"]),
    )
    print(
        f"Classes ({len(classes)}): {', '.join(classes)}\n"
        f"Images — train: {len(train_loader.dataset)}, "
        f"val: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}"
    )

    model = build_classifier(
        backbone=str(params["backbone"]),
        num_classes=len(classes),
        pretrained=bool(params["pretrained"]),
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(params["label_smoothing"]))
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=max(int(params["epochs"]), 1)
    )

    freeze_epochs = int(params["freeze_epochs"])
    patience = int(params["early_stopping_patience"])
    checkpoint_path = cfg.path("models_dir") / "classifier.pt"

    history: List[Dict[str, float]] = []
    best_f1, best_epoch, epochs_without_improvement = -1.0, -1, 0
    frozen = False
    start = time.time()

    for epoch in range(1, int(params["epochs"]) + 1):
        # Stage 1 -> stage 2 transition.
        if epoch <= freeze_epochs and not frozen:
            set_backbone_trainable(model, str(params["backbone"]), trainable=False)
            frozen = True
            print(f"Epoch {epoch}: backbone frozen (head-only warm-up)")
        elif epoch > freeze_epochs and frozen:
            set_backbone_trainable(model, str(params["backbone"]), trainable=True)
            frozen = False
            print(f"Epoch {epoch}: backbone unfrozen (full fine-tune)")

        train_loss, train_acc, train_f1 = run_epoch(
            model, train_loader, criterion, device, optimiser, f"epoch {epoch} train"
        )
        val_loss, val_acc, val_f1 = run_epoch(
            model, val_loader, criterion, device, None, f"epoch {epoch} val"
        )
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "train_macro_f1": train_f1,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
                "learning_rate": optimiser.param_groups[0]["lr"],
            }
        )
        print(
            f"epoch {epoch:>3}/{params['epochs']} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1, best_epoch, epochs_without_improvement = val_f1, epoch, 0
            save_checkpoint(
                path=checkpoint_path,
                model=model,
                backbone=str(params["backbone"]),
                classes=classes,
                image_size=int(params["image_size"]),
                metrics={
                    "best_epoch": epoch,
                    "val_macro_f1": val_f1,
                    "val_accuracy": val_acc,
                },
            )
            print(f"  -> new best (val macro-F1 {val_f1:.4f}), saved checkpoint")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping: no improvement for {patience} epochs.")
                break

    elapsed = time.time() - start
    print(
        f"\nTraining finished in {elapsed / 60:.1f} min. "
        f"Best val macro-F1 {best_f1:.4f} at epoch {best_epoch}."
    )

    history_path = cfg.path("metrics_dir") / "training_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "backbone": params["backbone"],
                "epochs_run": len(history),
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_f1,
                "training_minutes": round(elapsed / 60, 2),
                "device": device,
                "history": history,
            },
            fh,
            indent=2,
        )
    print(f"History: {history_path}\nCheckpoint: {checkpoint_path}")
    print("\nNext: python -m src.evaluate")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, dest="batch_size", default=None)
    parser.add_argument("--learning-rate", type=float, dest="learning_rate", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(
        cfg,
        {
            "backbone": args.backbone,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
        },
    )


if __name__ == "__main__":
    main()
