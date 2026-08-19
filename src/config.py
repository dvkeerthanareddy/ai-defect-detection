"""Configuration loading.

Every script reads its settings from ``configs/config.yaml`` through this
module so that paths and hyperparameters are never hard-coded in two places.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

# Repository root — this file lives at <root>/src/config.py
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "configs" / "config.yaml"


@dataclass
class Config:
    """Parsed view over config.yaml with paths resolved to absolutes."""

    raw: Dict[str, Any] = field(repr=False)

    # ---- convenience accessors -------------------------------------------

    @property
    def classes(self) -> List[str]:
        return list(self.raw["classes"])

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def seed(self) -> int:
        return int(self.raw["project"]["seed"])

    @property
    def classifier(self) -> Dict[str, Any]:
        return self.raw["classifier"]

    @property
    def detector(self) -> Dict[str, Any]:
        return self.raw["detector"]

    @property
    def split(self) -> Dict[str, float]:
        return self.raw["split"]

    @property
    def inference(self) -> Dict[str, Any]:
        return self.raw["inference"]

    @property
    def datasets(self) -> List[Dict[str, Any]]:
        """Datasets to combine, each with its alias map resolved to a real path.

        Falls back to a single entry built from ``paths.raw_dir`` so the older
        single-dataset scripts and configs keep working unchanged.
        """
        entries = self.raw.get("datasets")
        if not entries:
            return [{"name": "default", "dir": self.path("raw_dir"), "aliases": {}}]

        resolved = []
        for entry in entries:
            directory = Path(entry["dir"])
            # Copy the entry rather than rebuilding it from known keys: a
            # rebuild silently drops any field added to the YAML later, which is
            # exactly how MT-Defect's `exclude` went missing and its masks were
            # ingested as surfaces. Only the two derived fields are overridden.
            resolved.append(
                {
                    **entry,
                    "name": entry.get("name", directory.name),
                    "dir": directory if directory.is_absolute() else ROOT / directory,
                    "aliases": entry.get("aliases") or {},
                }
            )
        return resolved

    def path(self, key: str) -> Path:
        """Resolve a key from the ``paths`` section against the repo root."""
        value = self.raw["paths"][key]
        p = Path(value)
        return p if p.is_absolute() else ROOT / p

    def class_index(self, name: str) -> int:
        return self.classes.index(name)


def load_config(path: str | Path | None = None) -> Config:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as fh:
        return Config(raw=yaml.safe_load(fh))


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch is optional for pure data scripts
        pass


def get_device() -> str:
    """Pick the best available torch device (CUDA > Apple MPS > CPU)."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
