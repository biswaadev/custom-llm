"""Model configuration (source of truth for architecture).

Mirrors `configs/base.yaml`. Validated with pydantic so invalid configs
fail fast at startup instead of deep inside training.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, validator


class ModelConfig(BaseModel):
    """Decoder-only Transformer (GPT-style) configuration.

    All dimensions are in tokens / hidden units. head_dim is derived from
    d_model / n_heads unless overridden; the two must agree.
    """

    vocab_size: int = Field(default=32_000, gt=0)
    d_model: int = Field(default=768, gt=0)
    n_layers: int = Field(default=10, gt=0)
    n_heads: int = Field(default=12, gt=0)
    head_dim: int | None = Field(default=None, gt=0)
    max_seq_len: int = Field(default=2048, gt=0)
    rope_theta: float = Field(default=10_000.0, gt=0)
    ffn_hidden_dim: int = Field(default=2048, gt=0)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    bias: bool = Field(default=False)
    weight_tying: bool = Field(default=True)
    norm: str = Field(default="rmsnorm")
    norm_eps: float = Field(default=1.0e-5, gt=0)
    scale_attn_logits: bool = Field(default=True)
    use_flash_attention: bool = Field(default=False)

    @validator("head_dim", always=True)
    def _set_head_dim(cls, v, values):
        d_model = values.get("d_model")
        n_heads = values.get("n_heads")
        if v is None:
            if d_model is None or n_heads is None:
                return v
            if d_model % n_heads != 0:
                raise ValueError("d_model must be divisible by n_heads")
            return d_model // n_heads
        if d_model is not None and n_heads is not None and d_model != n_heads * v:
            raise ValueError("d_model must equal n_heads * head_dim")
        return v

    @validator("norm")
    def _validate_norm(cls, v):
        if v not in {"rmsnorm", "layernorm"}:
            raise ValueError("norm must be 'rmsnorm' or 'layernorm'")
        return v

    class Config:
        validate_assignment = True