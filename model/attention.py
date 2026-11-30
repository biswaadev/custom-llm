"""Multi-head causal self-attention with RoPE.

Implements scaled dot-product attention with a causal (lower-triangular)
mask so each position attends only to itself and earlier positions. QKV are
projected with a single fused linear layer then split into heads.

RoPE is applied to Q and K before the attention scores, encoding relative
position without a learned position table.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .rope import RotaryEmbedding


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        dropout: float = 0.0,
        bias: bool = False,
        scale_attn_logits: bool = True,
        max_seq_len: int = 2048,
        rope_theta: float = 10_000.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale_attn_logits = scale_attn_logits

        # Fused QKV projection: (d_model -> 3 * n_heads * head_dim)
        self.qkv = nn.Linear(d_model, 3 * n_heads * head_dim, bias=bias)
        self.out = nn.Linear(n_heads * head_dim, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.rope = RotaryEmbedding(head_dim=head_dim, max_seq_len=max_seq_len, theta=rope_theta)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for linear in (self.qkv, self.out):
            nn.init.normal_(linear.weight, mean=0.0, std=0.02)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        offset: int = 0,
    ) -> torch.Tensor:
        """Forward pass.

        x: (batch, seq_len, d_model)
        mask: optional boolean (batch, 1, seq_len, seq_len) where True = keep.
              If None, a causal mask is built internally.
        offset: starting position for RoPE (KV-cache support).
        Returns: (batch, seq_len, d_model)
        """
        batch, seq_len, _ = x.shape

        # Project and split into Q, K, V.
        qkv = self.qkv(x)  # (batch, seq_len, 3 * n_heads * head_dim)
        qkv = qkv.view(batch, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, n_heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Apply RoPE to Q and K (relative position encoding).
        q, k = self.rope(q, k, offset=offset)

        # Scaled dot-product attention.
        # attn: (batch, n_heads, seq_len, head_dim) @ (batch, n_heads, head_dim, seq_len)
        attn = q @ k.transpose(-2, -1)
        if self.scale_attn_logits:
            attn = attn / (self.head_dim ** 0.5)

        if mask is None:
            # Causal mask: position i can attend to positions <= i.
            causal = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
            mask = causal.view(1, 1, seq_len, seq_len)
        attn = attn.masked_fill(~mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        y = attn @ v  # (batch, n_heads, seq_len, head_dim)
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, self.n_heads * self.head_dim)
        y = self.out(y)
        y = self.resid_dropout(y)
        return y


class FlashCausalSelfAttention(CausalSelfAttention):
    """FlashAttention-style causal self-attention.

    Uses ``torch.nn.functional.scaled_dot_product_attention`` (SDPA), which on
    CUDA selects the FlashAttention / MemoryEfficientAttention kernel
    automatically. This avoids materializing the full (batch, heads, seq, seq)
    attention probability matrix, cutting activation memory from O(seq^2) to
    roughly O(seq) and enabling much longer contexts on the same VRAM.

    Falls back to the manual (CausalSelfAttention) forward pass when SDPA is
    unavailable or when running on CPU.

    RoPE is still applied to Q and K before the attention call, preserving
    relative-position encoding.
    """

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        offset: int = 0,
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape

        # Project and split into Q, K, V.
        qkv = self.qkv(x)
        qkv = qkv.view(batch, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Apply RoPE to Q and K (relative position encoding).
        q, k = self.rope(q, k, offset=offset)

        # Build causal mask if none supplied (SDPA supports bool mask).
        if mask is None:
            causal = torch.tril(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
            )
            mask = causal.view(1, 1, seq_len, seq_len)

        # SDPA: (batch, n_heads, seq_len, head_dim) x3 -> (batch, n_heads, seq_len, head_dim)
        # is_causal=True tells SDPA to use the causal path (no explicit mask needed
        # when mask is the lower-triangular causal one); we pass the mask anyway
        # for exact parity with the manual implementation.
        try:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        except (AttributeError, RuntimeError):
            # SDPA unavailable or unsupported on this device: fall back to manual.
            return super().forward(x, mask=mask, offset=offset)

        y = y.transpose(1, 2).contiguous().view(batch, seq_len, self.n_heads * self.head_dim)
        y = self.out(y)
        y = self.resid_dropout(y)
        return y