"""Training CLI entrypoint.

STUB for Phase 0/1: validates config + CLI wiring and exits cleanly on
``--dry-run`` so the CI smoke-test passes. Phase 3 replaces this with the
real training loop (mixed precision, grad accumulation, checkpoints, resume).

Usage:
    python -m training.train --config configs/base.yaml --steps 20 --device cpu --dry-run
"""

from __future__ import annotations

import argparse
import sys

import yaml


def run_train(
    config: str = "configs/base.yaml",
    steps: int = 0,
    device: str = "cpu",
    dry_run: bool = False,
) -> None:
    """Validate config and (optionally) perform a dry-run smoke test."""
    with open(config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print(f"[training.train] config={config} steps={steps} device={device} dry_run={dry_run}")
    print(f"[training.train] stage={cfg.get('training', {}).get('stage')}")
    print(f"[training.train] model={cfg.get('model', {}).get('d_model')}d / "
          f"{cfg.get('model', {}).get('n_layers')}L / {cfg.get('model', {}).get('n_heads')}H")

    if dry_run:
        print("[training.train] dry-run complete: config + CLI wiring OK (no training).")
        return

    print("[training.train] STUB: real training loop implemented in Phase 3.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the custom LLM (stub)")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true", help="validate config only, no training")
    args = parser.parse_args(argv)

    run_train(config=args.config, steps=args.steps, device=args.device, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())