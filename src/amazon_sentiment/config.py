"""Load and validate YAML experiment configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config and resolve relative paths against the repo root."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        cfg: dict[str, Any] = yaml.safe_load(handle)

    data = cfg["data"]
    for key in ("raw_dir", "processed_dir"):
        data[key] = str((REPO_ROOT / data[key]).resolve())

    paths = cfg["paths"]
    for key in ("models_dir", "metrics_dir", "figures_dir"):
        paths[key] = str((REPO_ROOT / paths[key]).resolve())

    ratios = (
        float(data["train_ratio"])
        + float(data["val_ratio"])
        + float(data["test_ratio"])
    )
    if abs(ratios - 1.0) > 1e-6:
        raise ValueError(f"train/val/test ratios must sum to 1.0, got {ratios}")

    return cfg


def ensure_dirs(cfg: dict[str, Any]) -> None:
    """Create output directories referenced by the config."""
    Path(cfg["data"]["raw_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["data"]["processed_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["models_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["metrics_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["figures_dir"]).mkdir(parents=True, exist_ok=True)
