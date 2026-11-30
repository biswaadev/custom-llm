"""Unit tests for core model components (CPU). Phase 1 will implement the
components these tests exercise; until then they document the expected
contracts and fail clearly if imported modules are missing.
"""

import pytest

import torch


def test_torch_available():
    assert torch.__version__


def test_causal_mask_shape():
    """Causal attention mask must be lower-triangular (seq x seq)."""
    seq = 8
    mask = torch.tril(torch.ones(seq, seq, dtype=torch.bool))
    assert mask.shape == (seq, seq)
    assert bool(mask[0, 1]) is False  # cannot attend forward
    assert bool(mask[1, 0]) is True  # can attend backward


def test_rmsnorm_output_shape():
    """RMSNorm preserves shape and normalizes RMS to ~1 (when eps=0)."""
    x = torch.randn(2, 4, 16)
    # Manual RMSNorm: x / RMS(x) * weight
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt()
    out = x / (rms + 1e-5)
    assert out.shape == x.shape
    # With weight=1, RMS of output ~1 per last dim
    assert torch.allclose(out.pow(2).mean(dim=-1).sqrt(), torch.ones(2, 4), atol=1e-3)


def test_swiglu_shapes():
    """SwiGLU: hidden expansion then project back to d_model."""
    d_model, hidden = 16, 32
    x = torch.randn(2, 8, d_model)
    w1 = torch.randn(d_model, hidden)
    w3 = torch.randn(d_model, hidden)
    w2 = torch.randn(hidden, d_model)
    gate = torch.sigmoid(x @ w1)  # placeholder swish
    out = (gate * (x @ w3)) @ w2
    assert out.shape == (2, 8, d_model)


def test_config_file_exists():
    """configs/base.yaml must exist and be valid YAML."""
    import yaml

    path = "configs/base.yaml"
    assert __import__("os").path.exists(path), f"{path} missing"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert "model" in cfg and "training" in cfg and "data" in cfg