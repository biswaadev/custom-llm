"""SwiGLU feed-forward network.

SwiGLU(x) = swish(x @ W1) ⊙ (x @ W3), then project back with W2.

Compared to GeLU FFN, SwiGLU is gated (like GLU) with a SiLU activation on
the gate. Empirically stronger at similar parameter count. hidden_dim is
typically int(2/3 * 4 * d_model) so the parameter count roughly matches a
4x GeLU FFN.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """Gated SwiGLU feed-forward block.

    x: (..., d_model) -> (..., d_model)
    """

    def __init__(self, d_model: int, hidden_dim: int, bias: bool = False, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=bias)  # gate projection (swish branch)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=bias)  # value projection
        self.w2 = nn.Linear(hidden_dim, d_model, bias=bias)  # down projection
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for linear in (self.w1, self.w2, self.w3):
            nn.init.normal_(linear.weight, mean=0.0, std=0.02)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # swish(x w1) * (x w3) -> down-project -> dropout
        gate = F.silu(self.w1(x))  # SiLU = x * sigmoid(x)
        value = self.w3(x)
        hidden = gate * value
        return self.dropout(self.w2(hidden))