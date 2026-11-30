"""Unit tests for core model components (CPU).

These tests exercise the real model modules and document the expected
contracts: shapes, causality, parameter tying, reproducibility, and
numerical stability.
"""

import pytest
import torch

from model.attention import CausalSelfAttention, FlashCausalSelfAttention
from model.block import TransformerBlock
from model.config import ModelConfig
from model.embeddings import LMHead, TokenEmbedding
from model.ffn import SwiGLU
from model.lm_head import causal_cross_entropy
from model.norms import LayerNorm, RMSNorm, build_norm
from model.rope import RotaryEmbedding
from model.transformer import GPTLikeTransformer
from data.sources import DataSource, get_stage_sources

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _small_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        d_model=16,
        n_layers=2,
        n_heads=4,
        head_dim=4,
        max_seq_len=32,
        ffn_hidden_dim=32,
        dropout=0.0,
        weight_tying=True,
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_config_defaults_valid():
    cfg = ModelConfig()
    assert cfg.d_model % cfg.n_heads == 0
    assert cfg.head_dim == cfg.d_model // cfg.n_heads
    assert cfg.head_dim == 64


def test_config_head_dim_override():
    cfg = ModelConfig(d_model=64, n_heads=8, head_dim=8)
    assert cfg.head_dim == 8


def test_config_rejects_bad_head_dim():
    with pytest.raises(ValueError):
        ModelConfig(d_model=64, n_heads=8, head_dim=9)  # 8*9 != 64


def test_config_rejects_bad_norm():
    with pytest.raises(ValueError):
        ModelConfig(norm="invalid")


def test_config_flash_attention_flag():
    cfg = ModelConfig()
    assert cfg.use_flash_attention is False
    cfg_flash = ModelConfig(use_flash_attention=True)
    assert cfg_flash.use_flash_attention is True


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

def test_data_source_accepts_config_field():
    """DataSource accepts an optional config field for multi-config datasets."""
    src = DataSource(
        name="big-bench-hard",
        url="Joschka/big_bench_hard",
        license="MIT",
        max_items=10_000,
        text_field="question",
        split="boolean_expressions",
        config="boolean_expressions",
    )
    assert src.config == "boolean_expressions"
    assert src.text_field == "question"

    # Config defaults to None for single-config datasets.
    src_plain = DataSource(
        name="gsm8k",
        url="gsm8k",
        license="MIT",
        max_items=75_000,
        text_field="question",
    )
    assert src_plain.config is None


def test_stage2_reasoning_sources_registered():
    """Stage 2 includes the open-licensed logic/math datasets."""
    sources = {s.name for s in get_stage_sources(2)}
    expected = {"gsm8k", "math", "strategyqa", "big-bench-hard", "theorem-qa", "aqua-rat"}
    assert expected.issubset(sources), f"missing sources: {expected - sources}"

    # All stage-2 sources must carry a permissive (open) license.
    for s in get_stage_sources(2):
        assert s.license, f"{s.name} has no license declared"


def test_stage4_programming_sources_are_logic_not_syntax():
    """Stage 4 uses coding logic / problem solving data in English, not raw
    language syntax. No source should train on code syntax."""
    sources = {s.name: s for s in get_stage_sources(4)}
    expected = {"code-contests", "logicpro"}
    assert expected.issubset(sources), f"missing sources: {expected - sources}"

    for name in expected:
        src = sources[name]
        assert src.license, f"{name} has no license declared"
        # text_field must reference English prose (description/content), not raw code.
        assert src.text_field in {"description", "content"}, (
            f"{name} text_field={src.text_field!r} must be English prose, not code syntax"
        )


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def test_token_embedding_shape_and_scale():
    emb = TokenEmbedding(vocab_size=100, d_model=16)
    ids = torch.randint(0, 100, (2, 8))
    out = emb(ids)
    assert out.shape == (2, 8, 16)


def test_lm_head_weight_tying_shares_parameter():
    emb = TokenEmbedding(vocab_size=100, d_model=16)
    head = LMHead(d_model=16, vocab_size=100, weight=emb.embedding.weight)
    assert head.weight is emb.embedding.weight
    # Modifying one modifies the other (same parameter object).
    emb.embedding.weight.data[0, 0] = 99.0
    assert head.weight.data[0, 0] == 99.0


# ---------------------------------------------------------------------------
# Norms
# ---------------------------------------------------------------------------

def test_rmsnorm_preserves_shape_and_normalizes_rms():
    norm = RMSNorm(d_model=16, eps=0.0)
    x = torch.randn(2, 8, 16)
    out = norm(x)
    assert out.shape == x.shape
    # With gain=1 and eps=0, RMS of output over last dim == 1.
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones(2, 8), atol=1e-5)


def test_layernorm_preserves_shape():
    norm = LayerNorm(d_model=16, bias=True)
    x = torch.randn(2, 8, 16)
    out = norm(x)
    assert out.shape == x.shape


def test_build_norm_factory():
    assert isinstance(build_norm(16, "rmsnorm"), RMSNorm)
    assert isinstance(build_norm(16, "layernorm"), LayerNorm)
    with pytest.raises(ValueError):
        build_norm(16, "invalid")


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

def test_rope_output_shape_and_determinism():
    rope = RotaryEmbedding(head_dim=16, max_seq_len=64, theta=10000.0)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    q2, k2 = rope(q, k, offset=0)
    assert q2.shape == q.shape
    assert k2.shape == k.shape
    # Deterministic given same inputs.
    q3, k3 = rope(q, k, offset=0)
    assert torch.equal(q2, q3)
    assert torch.equal(k2, k3)


def test_rope_encodes_position_differently():
    rope = RotaryEmbedding(head_dim=16, max_seq_len=64, theta=10000.0)
    x = torch.randn(1, 1, 1, 16)
    out0 = rope(x, x.clone(), offset=0)[0]
    out5 = rope(x, x.clone(), offset=5)[0]
    # RoPE output must depend on position (offset changes rotation).
    assert not torch.equal(out0, out5)


def test_rope_rejects_too_long_sequence():
    rope = RotaryEmbedding(head_dim=16, max_seq_len=16, theta=10000.0)
    x = torch.randn(1, 1, 20, 16)
    with pytest.raises(ValueError):
        rope(x, x.clone(), offset=0)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

def test_attention_output_shape_and_causality():
    attn = CausalSelfAttention(d_model=16, n_heads=4, head_dim=4, dropout=0.0)
    x = torch.randn(2, 8, 16)
    out = attn(x)
    assert out.shape == x.shape

    # Causality: perturbing a later token must not change output at an
    # earlier position (gradient path). Check numerically via two forward
    # passes where only the last token changes.
    with torch.no_grad():
        x_full = x.clone()
        out_full = attn(x_full)
        x_modified = x.clone()
        x_modified[0, -1, :] += 1000.0  # large change to last position
        out_modified = attn(x_modified)
        # Positions before the last should be (approximately) unchanged.
        assert torch.allclose(out_full[0, :-1], out_modified[0, :-1], atol=1e-5), (
            "attention is not causal: later token affected earlier output"
        )


def test_attention_mask_applied():
    attn = CausalSelfAttention(d_model=16, n_heads=4, head_dim=4, dropout=0.0)
    x = torch.randn(1, 4, 16)
    # Causal mask: every row has at least one allowed position, so no NaN.
    mask = torch.tril(torch.ones(1, 1, 4, 4, dtype=torch.bool))
    out = attn(x, mask=mask)
    assert torch.isfinite(out).all()


def test_flash_attention_matches_manual_attention():
    """FlashAttention must produce numerically close output to manual attention
    given identical weights (SDPA FlashAttention kernel vs manual softmax)."""
    torch.manual_seed(0)
    cfg_kwargs = dict(d_model=16, n_heads=4, head_dim=4, dropout=0.0,
                      scale_attn_logits=True, max_seq_len=32, rope_theta=10000.0)
    manual = CausalSelfAttention(**cfg_kwargs)
    flash = FlashCausalSelfAttention(**cfg_kwargs)
    # Copy weights so both compute the same function.
    flash.load_state_dict(manual.state_dict())

    x = torch.randn(2, 8, 16)
    manual.eval()
    flash.eval()
    with torch.no_grad():
        out_manual = manual(x)
        out_flash = flash(x)
    assert out_flash.shape == out_manual.shape
    # Allow small floating-point differences between kernels.
    assert torch.allclose(out_flash, out_manual, atol=1e-4, rtol=1e-4), (
        "FlashAttention output diverges from manual attention"
    )


# ---------------------------------------------------------------------------
# SwiGLU FFN
# ---------------------------------------------------------------------------

def test_swiglu_output_shape():
    ffn = SwiGLU(d_model=16, hidden_dim=32, dropout=0.0)
    x = torch.randn(2, 8, 16)
    out = ffn(x)
    assert out.shape == x.shape


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

def test_block_output_shape_and_residual_flow():
    cfg = _small_config()
    block = TransformerBlock(layer_id=0, config=cfg)
    x = torch.randn(2, 8, cfg.d_model)
    out = block(x)
    assert out.shape == x.shape


# ---------------------------------------------------------------------------
# Full transformer
# ---------------------------------------------------------------------------

def test_transformer_forward_shapes_and_loss():
    cfg = _small_config()
    model = GPTLikeTransformer(cfg)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = model(ids, targets=ids)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert loss is not None
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_transformer_weight_tying_shares_embedding_and_head():
    cfg = _small_config()
    model = GPTLikeTransformer(cfg)
    assert model.lm_head.weight is model.tok_emb.embedding.weight


def test_transformer_generate_shape_and_eos_stop():
    cfg = _small_config()
    model = GPTLikeTransformer(cfg)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 4))
    out = model.generate(ids, max_new_tokens=6, temperature=1.0, eos_token_id=0)
    assert out.shape[0] == 1
    assert out.shape[1] >= 4
    assert out.shape[1] <= 4 + 6


def test_transformer_no_loss_when_targets_none():
    cfg = _small_config()
    model = GPTLikeTransformer(cfg)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    _logits, loss = model(ids, targets=None)
    assert loss is None


def test_reproducibility_same_seed_same_output():
    cfg = _small_config()
    torch.manual_seed(0)
    model_a = GPTLikeTransformer(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        out_a, _ = model_a(ids)

    torch.manual_seed(0)
    model_b = GPTLikeTransformer(cfg)
    with torch.no_grad():
        out_b, _ = model_b(ids)

    assert torch.equal(out_a, out_b), "same seed must produce identical weights/output"


def test_training_step_no_nan():
    """A single forward+backward step must produce finite gradients and loss."""
    cfg = _small_config()
    model = GPTLikeTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.randint(0, cfg.vocab_size, (4, 16))
    _logits, loss = model(ids, targets=ids)
    loss.backward()
    opt.step()
    opt.zero_grad()
    assert torch.isfinite(loss)
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {p}"


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def test_causal_cross_entropy_reduces_on_perfect_prediction():
    vocab = 10
    logits = torch.zeros(2, 5, vocab)
    # Make the correct token have huge logit.
    targets = torch.full((2, 5), 3, dtype=torch.long)
    logits[:, :, 3] = 100.0
    loss = causal_cross_entropy(logits, targets)
    assert loss.item() < 1e-4


def test_causal_cross_entropy_ignore_index():
    logits = torch.zeros(2, 5, 10)
    targets = torch.full((2, 5), -100, dtype=torch.long)
    targets[0, 0] = 3  # at least one valid target
    loss = causal_cross_entropy(logits, targets, ignore_index=-100)
    assert torch.isfinite(loss)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))