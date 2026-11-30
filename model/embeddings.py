"""Token embeddings and the language-modeling output head.

- TokenEmbedding: standard nn.Embedding scaled by sqrt(d_model).
- LMHead: linear projection from d_model to vocab_size; weights can be tied
  to the token embedding matrix (weight tying) to save ~vocab_size*d_model
  params with minimal quality loss at small scale.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenEmbedding(nn.Module):
    """Token embeddings scaled by sqrt(d_model) (common Transformer convention)."""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (batch, seq_len) -> (batch, seq_len, d_model)
        return self.embedding(token_ids) * (self.d_model ** 0.5)


class LMHead(nn.Module):
    """Output head projecting hidden states to vocab logits.

    If weight_tying is True, the head weight is shared with the token
    embedding matrix (passed in externally).
    """

    def __init__(self, d_model: int, vocab_size: int, bias: bool = False, weight: nn.Parameter | None = None):
        super().__init__()
        if weight is not None:
            # Tied: share the embedding parameter (no new params).
            self.register_parameter("weight", weight)
        else:
            self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
        self.bias_param = nn.Parameter(torch.zeros(vocab_size)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.bias_param is not None:
            nn.init.zeros_(self.bias_param)
        if not hasattr(self.weight, "_tied"):
            nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: (batch, seq_len, d_model) -> logits: (batch, seq_len, vocab_size)
        return F.linear(hidden, self.weight, self.bias_param)