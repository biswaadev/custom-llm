"""Checkpoint save/load with config hash, RNG state, and resume support.

Each checkpoint stores:
- model state_dict
- optimizer state_dict
- scheduler step counter
- torch RNG state (for exact resume)
- global step counter
- best validation loss seen so far
- config hash (for reproducibility / config-drift detection)

Checkpoints are written atomically via a temp file + os.replace so a
crash mid-write never leaves a corrupt checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch


def config_hash(config: dict[str, Any]) -> str:
    """Stable SHA-256 hash of the configuration for reproducibility."""
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    config: dict[str, Any],
    best_val_loss: float | None = None,
    rng_state: torch.Tensor | None = None,
) -> None:
    """Save a training checkpoint to `path` (written atomically)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "step": step,
        "config_hash": config_hash(config),
        "config": config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_step": getattr(scheduler, "max_steps", 0),
        "best_val_loss": best_val_loss,
        "rng_state": rng_state if rng_state is not None else torch.get_rng_state(),
    }

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
) -> dict[str, Any]:
    """Load a checkpoint and return the saved metadata.

    Returns a dict with keys: step, config_hash, config, best_val_loss,
    scheduler_step. Raises FileNotFoundError if the checkpoint does not
    exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = torch.load(path, map_location="cpu", weights_only=False)

    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])

    return {
        "step": int(state.get("step", 0)),
        "config_hash": state.get("config_hash", ""),
        "config": state.get("config", {}),
        "best_val_loss": state.get("best_val_loss"),
        "scheduler_step": state.get("scheduler_step", 0),
        "rng_state": state.get("rng_state"),
    }


def latest_checkpoint(checkpoints_dir: str | Path, stage: int) -> Path | None:
    """Return the path to the latest checkpoint for a stage, or None."""
    checkpoints_dir = Path(checkpoints_dir)
    stage_dir = checkpoints_dir / f"stage{stage}"
    latest = stage_dir / "latest.pt"
    if latest.exists():
        return latest
    # Fall back to the most recent numbered checkpoint.
    candidates = sorted(stage_dir.glob("step_*.pt"))
    return candidates[-1] if candidates else None
