"""Causal language-modeling loss.

Cross-entropy over next-token predictions. Shifted targets are handled in
the transformer forward; this module exposes a small helper and label
smoothing option if needed later.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def causal_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """Compute next-token cross-entropy.

    logits: (batch, seq_len, vocab_size) — already shifted internally by caller.
    targets: (batch, seq_len) — ground-truth token ids aligned to logits.
    """
    logits = logits.view(-1, logits.size(-1))
    targets = targets.view(-1)
    return F.cross_entropy(logits, targets, ignore_index=ignore_index)


def label_smoothed_cross_entropy(logits, targets, smoothing: float = 0.1, ignore_index: int = -100):
    """Optional label-smoothed cross-entropy (not used by default)."""
    if smoothing <= 0.0:
        return causal_cross_entropy(logits, targets, ignore_index=ignore_index)
    logits = logits.view(-1, logits.size(-1))
    targets = targets.view(-1)
    n_classes = logits.size(-1)
    log_probs = F.log_softmax(logits, dim=-1)
    with torch.no_grad():
        true_dist = torch.full_like(log_probs, smoothing / (n_classes - 1))
        true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - smoothing)
        valid = targets != ignore_index
        true_dist = true_dist[valid]
        log_probs = log_probs[valid]
    return -(true_dist * log_probs).sum(dim=-1).mean()