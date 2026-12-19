"""Run directories and provenance: every run is reproducible from what it saves.

``results/<run_id>/`` gets ``config.json`` (the exact config), ``provenance.json``
(git commit and dirty flag, seed, model name/revision/commit, library versions,
Python, GPU) and the run's own outputs. Logging is local only.
"""

from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("torch", "transformers", "nnsight", "nnterp", "tokenizers", "numpy", "scikit-learn", "huggingface-hub")


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def git_state(root: Path = REPO_ROOT) -> dict:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def hardware() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        info["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["gpu_memory_gb"] = round(p.total_memory / 2**30, 2)
    except ImportError:
        pass
    return info


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def new_run(name: str, config: dict, *, seed: int, results_dir: str | Path = REPO_ROOT / "results", extra: dict | None = None) -> Path:
    """Create ``results/<timestamp>_<name>/`` and write config + provenance into it."""
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    run_dir = Path(results_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    git = git_state()
    if git["dirty"]:
        print(f"WARNING: working tree is dirty; commit {git['commit']} does not fully describe the code of {run_id}")
    provenance = {"run_id": run_id, "seed": seed, "git": git, "versions": versions(), "hardware": hardware(), **(extra or {})}
    save_json(config, run_dir / "config.json")
    save_json(provenance, run_dir / "provenance.json")
    return run_dir


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
