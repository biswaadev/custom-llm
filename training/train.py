"""Training CLI entrypoint (Phase 3).

Modes:
- ``--dry-run``: validate config, build the model, run a few forward /
  backward steps on synthetic data, assert finite loss, and exit.
  This is the CI smoke test — no checkpoints, no real data, fast.
- without ``--dry-run``: run the full training loop via
  ``training.trainer.run_stage`` (CPU locally, GPU on Modal).

Usage:
    # CI smoke test (config + one training step, no data):
    python -m training.train --config configs/base.yaml --steps 20 --device cpu --dry-run

    # Real CPU training:
    python -m training.train --config configs/base.yaml --device cpu

    # Resume from latest checkpoint:
    python -m training.train --config configs/base.yaml --resume \
        --checkpoints-dir checkpoints --datasets-dir data/processed
"""

from __future__ import annotations

import argparse
import sys
import time

import torch
import yaml

from .losses import causal_cross_entropy
from .trainer import run_stage


def _build_model(config_dict: dict, device: str):
    """Build the Transformer from a config dict and move to device."""
    return build_model_from_config(config_dict, device)


def _synthetic_batch(batch_size: int, seq_len: int, vocab_size: int,
                     device: str) -> tuple:
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    return input_ids, input_ids.clone()


def run_dry_run(config: str, steps: int, device: str) -> None:
    """Smoke test: build the model and run `steps` training steps on
    synthetic data, asserting finite loss. No checkpoints, no real data."""
    with open(config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    vocab_size = int(model_cfg["vocab_size"])
    seq_len = int(train_cfg.get("seq_len", model_cfg.get("max_seq_len", 2048)))
    per_device_batch = int(train_cfg.get("per_device_batch", 1))
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg["weight_decay"])
    beta1 = float(train_cfg["beta1"])
    beta2 = float(train_cfg["beta2"])
    eps = float(train_cfg["eps"])
    grad_clip = float(train_cfg["grad_clip"])

    torch.manual_seed(int(train_cfg.get("seed", 42)))

    model = _build_model(model_cfg, device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        weight_decay=weight_decay,
    )

    # Dry-run smoke test: cap steps and use grad_accum=1 so the CI job stays
    # fast even on the full config. grad_accum is only meaningful for real
    # training runs via run_stage().
    smoke_steps = max(1, min(steps, 5))
    grad_accum = 1

    print(
        f"[training.train] dry-run: config={config} device={device} "
        f"steps={smoke_steps} model={model_cfg.get('d_model')}d / "
        f"{model_cfg.get('n_layers')}L / {model_cfg.get('n_heads')}H"
    )

    step = 0
    running_loss = 0.0
    start = time.time()
    while step < smoke_steps:
        x, _y = _synthetic_batch(
            batch_size=per_device_batch,
            seq_len=seq_len,
            vocab_size=vocab_size,
            device=device,
        )
        _logits, loss = model(x, targets=x)
        if loss is None:
            loss = causal_cross_entropy(_logits, x)
        loss.backward()

        running_loss += float(loss)
        step += 1

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / step
        running_loss = 0.0
        if not torch.isfinite(torch.tensor(avg_loss)):
            raise RuntimeError(f"non-finite loss at dry-run step {step}")
        print(f"[training.train] dry-run step={step} loss={avg_loss:.4f}")

    elapsed = time.time() - start
    print(
        f"[training.train] dry-run complete: {smoke_steps} steps, "
        f"finite loss, elapsed={elapsed:.1f}s"
    )


def run_train(*, config: str = "configs/base.yaml", steps: int = 20,
              device: str = "cpu", dry_run: bool = False,
              resume: bool = False, checkpoints_dir: str = "checkpoints",
              datasets_dir: str = "data/processed",
              max_minutes: int = 120) -> None:
    """Run a dry-run smoke test or a full training stage."""
    if dry_run:
        run_dry_run(config=config, steps=steps, device=device)
        return
    run_stage(
        stage=1,
        config_path=config,
        resume=resume,
        checkpoints_dir=checkpoints_dir,
        datasets_dir=datasets_dir,
        max_minutes=max_minutes,
        device=device,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the custom LLM")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--steps", type=int, default=20,
                        help="steps for dry-run smoke test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate config + smoke test, no training")
    parser.add_argument("--resume", action="store_true",
                        help="resume from latest checkpoint")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--datasets-dir", default="data/processed")
    parser.add_argument("--max-minutes", type=int, default=120)
    args = parser.parse_args(argv)

    run_train(
        config=args.config,
        steps=args.steps,
        device=args.device,
        dry_run=args.dry_run,
        resume=args.resume,
        checkpoints_dir=args.checkpoints_dir,
        datasets_dir=args.datasets_dir,
        max_minutes=args.max_minutes,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
