"""Normalization layers.

RMSNorm (default): scales input by inverse RMS, keeps a learnable gain.
LayerNorm: optional alternative for ablation/comparison.

Both operate on the last dimension (d_model).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    y = gain * x / sqrt(mean(x^2, dim=-1, keepdim=True) + eps)

    Cheaper than LayerNorm (no centering, no bias), slightly more stable
    for small models. Equivalent to LayerNorm without the mean subtraction
    and without the bias term.
    """

    def __init__(self, d_model: int, eps: float = 1.0e-5):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_model)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        return self.gain * x_normed


class LayerNorm(nn.Module):
    """Standard LayerNorm with learnable gain and bias (kept as option)."""

    def __init__(self, d_model: int, eps: float = 1.0e-5, bias: bool = False):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        x_normed = (x - mean) * torch.rsqrt(variance + self.eps)
        out = self.gain * x_normed
        if self.bias is not None:
            out = out + self.bias
        return out


def build_norm(d_model: int, norm_type: str = "rmsnorm", eps: float = 1.0e-5, bias: bool = False) -> nn.Module:
    """Factory returning the requested normalization module."""
    if norm_type == "rmsnorm":
        return RMSNorm(d_model, eps=eps)
    if norm_type == "layernorm":
        return LayerNorm(d_model, eps=eps, bias=bias)
    raise ValueError(f"Unknown norm type: {norm_type}")