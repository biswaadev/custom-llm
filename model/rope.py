"""Rotary Positional Embeddings (RoPE).

Implements GPT-NeoX / LLaMA style rotary embeddings applied to queries and
keys. RoPE encodes relative position by rotating pairs of hidden dimensions
by angle m * theta, where m is the position offset.

Advantages over learned/sinusoidal positions:
- Relative position inductive bias (attention depends on offset).
- Better extrapolation to longer sequences than seen in training.
- No position-id embedding table to store/learn.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin caches and applies RoPE to the last dim of q/k.

    head_dim must be even. For each pair (2i, 2i+1) we rotate by
    position * inv_freq[i], where inv_freq[i] = 1 / theta^(2i / head_dim).
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # inv_freq: (head_dim // 2,)
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build cos/sin caches for positions [0, max_seq_len).
        # t: (max_seq_len, 1), inv_freq: (1, head_dim//2) -> freqs: (max_seq_len, head_dim//2)
        t = torch.arange(max_seq_len, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)
        # Interleave to match QK layout (x1, x1, x2, x2, ...): cos/sin repeated per pair.
        emb = torch.cat((freqs, freqs), dim=-1)  # (max_seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)  # (1,1,T,D)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)  # (1,1,T,D)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate half the hidden dims: split into two halves, swap and negate."""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to q and k.

        q, k: (batch, n_heads, seq_len, head_dim)
        offset: starting position (useful for KV-cache / incremental decoding).
        Returns (q_rope, k_rope) with same shapes.
        """
        seq_len = q.shape[2]
        if offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"offset+seq_len ({offset + seq_len}) exceeds max_seq_len ({self.max_seq_len}); "
                "increase max_seq_len or reduce sequence length."
            )
        # Registered buffers are typed as Tensor | Module by mypy; cast to
        # Tensor so they can be indexed/sliced.
        cos = cast(torch.Tensor, self.cos_cached)[
            :, :, offset : offset + seq_len, :
        ]  # (1,1,seq,D)
        sin = cast(torch.Tensor, self.sin_cached)[
            :, :, offset : offset + seq_len, :
        ]

        q_rope = q * cos + self._rotate_half(q) * sin
        k_rope = k * cos + self._rotate_half(k) * sin
        return q_rope, k_rope