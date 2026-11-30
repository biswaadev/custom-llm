"""Model components: decoder-only Transformer implemented manually in PyTorch.

Components (see PROJECT_DESIGN.md §2):
- config: ModelConfig (pydantic, source of truth for architecture)
- embeddings: token embeddings + tied output head
- rope: RoPE positional encoding
- attention: multi-head causal self-attention
- ffn: SwiGLU feed-forward network
- norms: RMSNorm (+ optional LayerNorm)
- block: Transformer block (pre-norm residual connections)
- transformer: full decoder stack
- lm_head: language modeling head + causal cross-entropy
"""

from .attention import CausalSelfAttention, FlashCausalSelfAttention
from .block import TransformerBlock
from .config import ModelConfig
from .embeddings import LMHead, TokenEmbedding
from .ffn import SwiGLU
from .lm_head import causal_cross_entropy, label_smoothed_cross_entropy
from .norms import LayerNorm, RMSNorm, build_norm
from .rope import RotaryEmbedding
from .transformer import GPTLikeTransformer

__all__ = [
    "CausalSelfAttention",
    "FlashCausalSelfAttention",
    "GPTLikeTransformer",
    "LMHead",
    "LayerNorm",
    "ModelConfig",
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLU",
    "TokenEmbedding",
    "TransformerBlock",
    "build_norm",
    "causal_cross_entropy",
    "label_smoothed_cross_entropy",
]