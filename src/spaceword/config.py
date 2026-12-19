"""YAML configs. Relative paths in a config are relative to the repository root."""

from __future__ import annotations

from pathlib import Path

import yaml

from .runlog import REPO_ROOT


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p
