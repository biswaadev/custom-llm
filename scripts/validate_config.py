"""Validate configs/base.yaml against a minimal schema.

Run in CI (validate-config job) and locally before training.
"""

import sys
from pathlib import Path

import yaml


def validate(path: str) -> None:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    errors: list[str] = []

    model = cfg.get("model", {})
    if model.get("d_model", 0) % model.get("n_heads", 1) != 0:
        errors.append("model.d_model must be divisible by model.n_heads")
    if model.get("head_dim") and model.get("d_model") != model.get("n_heads") * model.get("head_dim"):
        errors.append("model.d_model must equal n_heads * head_dim")
    if not (0.0 <= model.get("dropout", 0.0) < 1.0):
        errors.append("model.dropout must be in [0, 1)")

    training = cfg.get("training", {})
    if training.get("gpu") not in {"t4", "l4", "a10g", "a100"}:
        errors.append("training.gpu must be one of t4/l4/a10g/a100")
    if training.get("grad_accum", 0) < 1:
        errors.append("training.grad_accum must be >= 1")
    if not (0.0 < training.get("lr", 0.0)):
        errors.append("training.lr must be > 0")

    data = cfg.get("data", {})
    if not (0.0 < data.get("val_split", 0.0) < 1.0):
        errors.append("data.val_split must be in (0, 1)")

    if errors:
        print(f"CONFIG INVALID ({path}):")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    print(f"CONFIG OK ({path})")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "configs/base.yaml"
    validate(target)