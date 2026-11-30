"""Training loss functions for causal language modeling.

Wraps the model-level causal cross-entropy (model/lm_head.py) with
training-specific options such as label smoothing and loss normalization
across gradient accumulation steps.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def causal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Compute next-token cross-entropy loss.

    logits: (batch, seq_len, vocab_size) — already shifted by the model
            forward so logits[:, i] predicts targets[:, i].
    targets: (batch, seq_len) — ground-truth token ids aligned to logits.
    ignore_index: target id to exclude from the loss (padding).
    label_smoothing: epsilon for label smoothing; 0.0 disables it.

    Returns a scalar loss tensor.
    """
    logits = logits.reshape(-1, logits.size(-1))
    targets = targets.reshape(-1)
    if label_smoothing and label_smoothing > 0.0:
        return _label_smoothed_cross_entropy(
            logits, targets, smoothing=label_smoothing, ignore_index=ignore_index
        )
    return F.cross_entropy(logits, targets, ignore_index=ignore_index)


def _label_smoothed_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smoothing: float,
    ignore_index: int,
) -> torch.Tensor:
    """Label-smoothed cross-entropy over valid (non-ignored) targets."""
    n_classes = logits.size(-1)
    log_probs = F.log_softmax(logits, dim=-1)
    with torch.no_grad():
        true_dist = torch.full_like(log_probs, smoothing / (n_classes - 1))
        true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - smoothing)
        valid = targets != ignore_index
        true_dist = true_dist[valid]
        log_probs = log_probs[valid]
    return -(true_dist * log_probs).sum(dim=-1).mean()


def normalize_loss(loss: torch.Tensor, grad_accum: int) -> torch.Tensor:
    """Scale loss by gradient accumulation count so the effective batch
    gradient magnitude stays stable across accumulation steps."""
    return loss / float(grad_accum)
