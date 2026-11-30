"""Transformer block: pre-norm residual attention + SwiGLU FFN.

Pre-norm layout (LLaMA / GPT-J style):
    h = x + attn(norm1(x))
    out = h + ffn(norm2(h))

Pre-norm stabilizes training of small/deep models because the residual
stream always receives a well-scaled gradient; LayerNorm/RMSNorm is applied
inside each sub-layer rather than after the residual add.
"""

from __future__ import annotations

import torch
from torch import nn

from .attention import CausalSelfAttention, FlashCausalSelfAttention
from .ffn import SwiGLU
from .norms import build_norm


class TransformerBlock(nn.Module):
    def __init__(self, layer_id: int, config):
        super().__init__()
        self.layer_id = layer_id
        self.config = config

        self.norm1 = build_norm(config.d_model, config.norm, config.norm_eps, bias=config.bias)
        attn_cls = FlashCausalSelfAttention if getattr(config, "use_flash_attention", False) else CausalSelfAttention
        self.attn = attn_cls(
            d_model=config.d_model,
            n_heads=config.n_heads,
            head_dim=config.head_dim,
            dropout=config.dropout,
            bias=config.bias,
            scale_attn_logits=config.scale_attn_logits,
            max_seq_len=config.max_seq_len,
            rope_theta=config.rope_theta,
        )
        self.norm2 = build_norm(config.d_model, config.norm, config.norm_eps, bias=config.bias)
        self.ffn = SwiGLU(
            d_model=config.d_model,
            hidden_dim=config.ffn_hidden_dim,
            bias=config.bias,
            dropout=config.dropout,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, offset: int = 0) -> torch.Tensor:
        # Pre-norm residual: x + sublayer(norm(x))
        h = x + self.attn(self.norm1(x), mask=mask, offset=offset)
        out = h + self.ffn(self.norm2(h))
        return out