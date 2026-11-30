"""Train / evaluation loop for the custom LLM (Phase 3).

Features:
- Mixed precision (autocast + GradScaler on CUDA, plain fp32 on CPU)
- Gradient accumulation for large effective batches on small devices
- Gradient clipping, cosine LR with warmup
- Train / val loss monitoring
- Checkpointing every N steps + final; resume from latest checkpoint
- Hard time cap (max_minutes) so a job never runs past its budget

Entry point: ``run_stage(...)`` — called by ``modal_app.py`` for Modal GPU
runs and by ``training.train`` for local CPU runs.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .checkpoint import config_hash, load_checkpoint, latest_checkpoint, save_checkpoint
from .losses import causal_cross_entropy
from .scheduler import CosineWarmupScheduler
from ..model.config import ModelConfig
from ..model.transformer import GPTLikeTransformer


def _build_model(config_dict: dict, device: str) -> GPTLikeTransformer:
    """Instantiate the Transformer from a config dict and move to device."""
    model_cfg = ModelConfig(**config_dict)
    model = GPTLikeTransformer(model_cfg)
    model.to(device)
    return model


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float,
                     beta1: float, beta2: float, eps: float) -> torch.optim.Optimizer:
    """AdamW optimizer with weight decay decoupled from the gradient step."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        weight_decay=weight_decay,
    )


def _synthetic_batch(batch_size: int, seq_len: int, vocab_size: int,
                     device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a random (input, target) batch for smoke testing without data."""
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    # Causal LM: targets mirror the input; the model shifts internally.
    return input_ids, input_ids.clone()


def _load_real_dataloaders(datasets_dir: str, stage: int, seq_len: int,
                           batch_size: int) -> tuple[DataLoader | None, DataLoader | None]:
    """Build train/val DataLoaders from processed data shards, if available.

    Returns (train_loader, val_loader); either may be None if the shards
    or tokenizer are missing, in which case the caller falls back to
    synthetic batches.
    """
    try:
        from data.dataloader import build_dataloader
        from data.tokenize import load_tokenizer
    except ImportError:
        return None, None

    datasets_path = Path(datasets_dir)
    tokenizer_path = datasets_path / "tokenizer" / "tokenizer.json"
    if not tokenizer_path.exists():
        return None, None
    try:
        tok = load_tokenizer(str(tokenizer_path))
    except Exception:
        return None, None

    train_shard = datasets_path / "splits" / f"stage{stage}_train.txt"
    val_shard = datasets_path / "splits" / f"stage{stage}_val.txt"
    train_loader = None
    val_loader = None
    if train_shard.exists():
        train_loader = build_dataloader(
            shard_paths=[str(train_shard)],
            tokenizer=tok,
            seq_len=seq_len,
            batch_size=batch_size,
        )
    if val_shard.exists():
        val_loader = build_dataloader(
            shard_paths=[str(val_shard)],
            tokenizer=tok,
            seq_len=seq_len,
            batch_size=batch_size,
        )
    return train_loader, val_loader


def _evaluate(model: nn.Module, val_loader, device: str, max_val_batches: int,
              use_amp: bool, dtype: torch.dtype) -> float:
    """Run a validation pass and return average val loss."""
    if val_loader is None:
        return float("nan")
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for x, y in val_loader:
            if n_batches >= max_val_batches:
                break
            x = x.to(device)
            y = y.to(device)
            if use_amp and dtype == torch.bfloat16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _logits, loss = model(x, targets=x)
            elif use_amp:
                with torch.cuda.amp.autocast():
                    _logits, loss = model(x, targets=x)
            else:
                _logits, loss = model(x, targets=x)
            if loss is not None and torch.isfinite(loss):
                total_loss += float(loss)
                n_batches += 1
    model.train()
    return total_loss / max(1, n_batches)


def _save_checkpoint(step: int, model: nn.Module, optimizer: torch.optim.Optimizer,
                     scheduler: CosineWarmupScheduler, config: dict,
                     checkpoints_dir: str, stage: int,
                     best_val_loss: float | None, final: bool = False) -> None:
    """Persist a numbered checkpoint and refresh the 'latest' pointer."""
    from .checkpoint import save_checkpoint  # local import (package context)

    stage_dir = Path(checkpoints_dir) / f"stage{stage}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    name = "final.pt" if final else f"step_{step}.pt"
    save_checkpoint(
        stage_dir / name,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        step=step,
        config=config,
        best_val_loss=best_val_loss,
    )

    latest = stage_dir / "latest.pt"
    latest_tmp = latest.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "config_hash": config_hash(config),
            "path": f"stage{stage}/{name}",
        },
        latest_tmp,
    )
    os.replace(latest_tmp, latest)


def run_stage(*, stage: int, config_path: str, resume: bool,
              checkpoints_dir: str, datasets_dir: str, max_minutes: int,
              device: str) -> None:
    """Run one training stage.

    Args:
        stage: training stage number (1=pretrain, 2=reasoning, ...).
        config_path: path to configs/base.yaml.
        resume: if True, load the latest checkpoint and continue.
        checkpoints_dir: directory to read/write checkpoints.
        datasets_dir: directory with processed data + tokenizer.
        max_minutes: hard wall-clock time cap in minutes.
        device: "cpu" or "cuda".
    """
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_cfg = config["model"]
    train_cfg = config["training"]

    vocab_size = int(model_cfg["vocab_size"])
    seq_len = int(train_cfg.get("seq_len", model_cfg.get("max_seq_len", 2048)))
    per_device_batch = int(train_cfg.get("per_device_batch", 1))
    grad_accum = max(1, int(train_cfg.get("grad_accum", 1)))
    lr = float(train_cfg["lr"])
    min_lr = float(train_cfg["min_lr"])
    warmup_steps = int(train_cfg["warmup_steps"])
    weight_decay = float(train_cfg["weight_decay"])
    beta1 = float(train_cfg["beta1"])
    beta2 = float(train_cfg["beta2"])
    eps = float(train_cfg["eps"])
    grad_clip = float(train_cfg["grad_clip"])
    mixed_precision = train_cfg.get("mixed_precision", "bf16")
    grad_ckpt = bool(train_cfg.get("gradient_checkpointing", False))
    log_every = max(1, int(train_cfg.get("log_every", 10)))
    eval_every = max(0, int(train_cfg.get("eval_every", 500)))
    save_every = max(0, int(train_cfg.get("save_every", 1000)))
    seed = int(train_cfg.get("seed", 42))
    max_steps = max(1, int(train_cfg.get("max_steps", 0)) or 10_000)

    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    # ------------------------------------------------------------------
    # Model, optimizer, scheduler
    # ------------------------------------------------------------------
    model = _build_model(model_cfg, device)
    optimizer = _build_optimizer(model, lr, weight_decay, beta1, beta2, eps)
    scheduler = CosineWarmupScheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        lr=lr,
        min_lr=min_lr,
    )

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    start_step = 0
    best_val_loss: float | None = None
    if resume:
        ckpt_path = latest_checkpoint(checkpoints_dir, stage)
        if ckpt_path is not None:
            meta = load_checkpoint(
                ckpt_path, model=model, optimizer=optimizer, scheduler=scheduler
            )
            start_step = int(meta["step"])
            best_val_loss = meta.get("best_val_loss")
            rng_state = meta.get("rng_state")
            if rng_state is not None:
                torch.set_rng_state(rng_state)
            print(
                f"[trainer] resumed from {ckpt_path} at step {start_step} "
                f"(config_hash={meta.get('config_hash')})"
            )
        else:
            print(f"[trainer] no checkpoint found for stage {stage}; starting fresh")

    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # Mixed precision (CUDA only). bf16 needs no GradScaler.
    use_amp = device == "cuda" and mixed_precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler() if (use_amp and dtype == torch.float16) else None

    # ------------------------------------------------------------------
    # Data: real shards if available, otherwise synthetic batches
    # ------------------------------------------------------------------
    train_loader, val_loader = _load_real_dataloaders(
        datasets_dir=datasets_dir,
        stage=stage,
        seq_len=seq_len,
        batch_size=per_device_batch,
    )
    use_synthetic = train_loader is None
    train_iter = iter(train_loader) if train_loader is not None else None

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    model.train()
    step = start_step
    micro_step = 0
    running_loss = 0.0
    start_time = time.time()
    deadline = start_time + max_minutes * 60.0

    print(
        f"[trainer] stage={stage} device={device} grad_accum={grad_accum} "
        f"amp={use_amp} synthetic={use_synthetic} max_steps={max_steps} "
        f"max_minutes={max_minutes}"
    )

    while step < max_steps and time.time() < deadline:
        # --- fetch a batch ------------------------------------------------
        if use_synthetic:
            x, y = _synthetic_batch(
                batch_size=per_device_batch,
                seq_len=seq_len,
                vocab_size=vocab_size,
                device=device,
            )
        else:
            assert train_iter is not None
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            x = x.to(device)
            y = y.to(device)

        # --- forward + backward ------------------------------------------
        if use_amp and dtype == torch.bfloat16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _logits, loss = model(x, targets=x)
        elif use_amp:
            with torch.cuda.amp.autocast():
                _logits, loss = model(x, targets=x)
        else:
            _logits, loss = model(x, targets=x)

        if loss is None:
            loss = causal_cross_entropy(_logits, y)

        # Scale for gradient accumulation so the effective-batch gradient
        # magnitude stays stable.
        (loss / float(grad_accum)).backward()

        running_loss += float(loss) * grad_accum  # un-scaled for logging
        micro_step += 1

        # --- optimizer step every grad_accum micro-batches ---------------
        if micro_step % grad_accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step(step)
            step += 1
            micro_step = 0

            # --- logging --------------------------------------------------
            if step % log_every == 0:
                avg_loss = running_loss / max(1, grad_accum)
                running_loss = 0.0
                elapsed = time.time() - start_time
                print(
                    f"[trainer] step={step} loss={avg_loss:.4f} "
                    f"lr={scheduler.get_lr(step):.2e} elapsed={elapsed:.0f}s"
                )

            # --- evaluation ----------------------------------------------
            if eval_every > 0 and step % eval_every == 0:
                val_loss = _evaluate(model, val_loader, device,
                                     max_val_batches=50,
                                     use_amp=use_amp, dtype=dtype)
                if best_val_loss is None or val_loss < best_val_loss:
                    best_val_loss = val_loss
                print(
                    f"[trainer] step={step} val_loss={val_loss:.4f} "
                    f"best_val_loss={best_val_loss:.4f}"
                )

            # --- checkpoint ----------------------------------------------
            if save_every > 0 and step % save_every == 0:
                _save_checkpoint(step, model, optimizer, scheduler, config,
                                 checkpoints_dir, stage, best_val_loss)

    # ------------------------------------------------------------------
    # Final checkpoint
    # ------------------------------------------------------------------
    _save_checkpoint(step, model, optimizer, scheduler, config,
                     checkpoints_dir, stage, best_val_loss, final=True)

    elapsed = time.time() - start_time
    print(
        f"[trainer] stage={stage} done: step={step} "
        f"best_val_loss={best_val_loss} elapsed={elapsed:.0f}s"
    )
