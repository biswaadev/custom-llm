"""Smoke tests for Phase 3 training components (CPU only).

These tests exercise the training loop building blocks without torch GPU:
- causal cross-entropy loss is finite and decreases on good predictions
- cosine LR scheduler warms up then decays
- config hash is deterministic

Run with: pytest tests/ -q
"""

import torch

from training.checkpoint import config_hash
from training.losses import causal_cross_entropy
from training.scheduler import CosineWarmupScheduler


def test_causal_cross_entropy_finite():
    """Loss must be finite for random logits and valid targets."""
    logits = torch.randn(2, 4, 10)
    targets = torch.randint(0, 10, (2, 4))
    loss = causal_cross_entropy(logits, targets)
    assert torch.isfinite(loss)
    assert loss.dim() == 0


def test_causal_cross_entropy_reduces_on_perfect_prediction():
    """Assigning huge logit to the correct token drives loss toward zero."""
    vocab = 10
    logits = torch.zeros(2, 5, vocab)
    targets = torch.full((2, 5), 3, dtype=torch.long)
    logits[:, :, 3] = 100.0
    loss = causal_cross_entropy(logits, targets)
    assert loss.item() < 1e-4


def test_causal_cross_entropy_ignore_index():
    """Ignored targets (-100) must not contribute to the loss."""
    logits = torch.zeros(2, 5, 10)
    targets = torch.full((2, 5), -100, dtype=torch.long)
    targets[0, 0] = 3  # at least one valid target
    loss = causal_cross_entropy(logits, targets, ignore_index=-100)
    assert torch.isfinite(loss)


def test_scheduler_warmup_increases_lr():
    """LR starts at 0 and rises linearly to base lr during warmup."""
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = CosineWarmupScheduler(
        optimizer=opt, warmup_steps=10, max_steps=100, lr=1e-3, min_lr=1e-5
    )
    lrs = [sched.get_lr(step) for step in range(11)]
    assert lrs[0] == 0.0, "warmup starts at zero LR"
    assert lrs[5] > lrs[0], "LR increases during warmup"
    assert lrs[10] == 1e-3, "LR reaches base lr at end of warmup"


def test_scheduler_decays_after_warmup():
    """LR decays toward min_lr after warmup completes."""
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = CosineWarmupScheduler(
        optimizer=opt, warmup_steps=2, max_steps=10, lr=1e-3, min_lr=1e-5
    )
    mid = sched.get_lr(5)
    late = sched.get_lr(9)
    assert 1e-5 <= late <= mid <= 1e-3, "LR decays monotonically after warmup"


def test_config_hash_deterministic():
    """Same config yields same hash; different config yields different hash."""
    cfg_a = {"a": 1, "b": 2}
    cfg_b = {"b": 2, "a": 1}  # same content, different key order
    assert config_hash(cfg_a) == config_hash(cfg_b)
    assert len(config_hash(cfg_a)) == 16
    assert config_hash({"a": 1}) != config_hash({"a": 2})
