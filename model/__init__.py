"""Model components: decoder-only Transformer implemented manually in PyTorch.

Components (see PROJECT_DESIGN.md §2):
- embeddings: token embeddings + tied output head
- rope: RoPE positional encoding
- attention: multi-head causal self-attention
- ffn: SwiGLU feed-forward network
- norms: RMSNorm (+ optional LayerNorm)
- block: Transformer block with pre-norm residual connections
- transformer: full decoder stack
- lm_head: language modeling head + causal cross-entropy
"""

__all__ = [
    "config",
    "embeddings",
    "rope",
    "attention",
    "ffn",
    "norms",
    "block",
    "transformer",
    "lm_head",
]