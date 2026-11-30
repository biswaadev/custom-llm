# TEEKSHA — Custom Language Model From Scratch

An independently implemented, decoder-only Transformer language model built with Python and PyTorch, trained in stages on Modal GPUs, served via FastAPI, and extended with inference-time web retrieval.

**TEEKSHA** = TEEK (small yet efficient) + SHA (the binary stuff). Target ~50M–100M parameters
initially, optimized for math, coding logic, and general problem solving.

## Target capabilities
- Natural English understanding and fluent generation
- Instruction following and conversational ability
- Logical reasoning and problem solving
- General knowledge Q&A
- Programming concept explanation (not syntax memorization)
- Coherent, on-topic responses

## Design focus: math, coding logic, and problem solving
The model is optimized for general problem-solving logic and mathematics, not for fluency in any one programming language. It learns to reason through math word problems, logic puzzles, and code-concept explanations. Language-specific syntax is deliberately excluded from training data; syntax is taught through documentation and reference material at inference time instead. This keeps training data focused on reasoning patterns rather than rote memorization of syntax.

**Design target:** ~50M–100M parameters initially (first config ≈ 95M with tied embeddings), scalable to 200M / 500M / 1B via config only. Data quality, stable training, and honest evaluation are prioritized over parameter count.

## Modern architecture techniques
- **RoPE** (rotary positional embeddings): relative position encoding with better length extrapolation than learned positions.
- **SwiGLU** feed-forward network: gated activation, stronger than GeLU at similar parameter count.
- **RMSNorm**: cheaper and slightly more stable than LayerNorm for small models.
- **FlashAttention** (optional, `use_flash_attention` in configs/base.yaml): uses `torch.nn.functional.scaled_dot_product_attention`, which on CUDA selects the FlashAttention / MemoryEfficientAttention kernel. Cuts attention activation memory from O(seq²) to roughly O(seq), enabling longer contexts on smaller GPUs. Falls back to the manual attention implementation on CPU or when SDPA is unavailable.

## Data quality: openly licensed sources
Training data is drawn exclusively from high-quality, openly licensed repositories:
- **TinyStories** (MIT) — simple synthetic stories for grammar and vocab
- **Wikipedia** (CC-BY-SA) — clean encyclopedic English
- **Common Pile v0.1 wikimedia** (CC-BY-SA / public domain) — large, diverse openly licensed text for linguistic quality and reduced bias
- Stage 2+ reasoning sources (GSM8K, MATH, StrategyQA, BIG-Bench Hard, TheoremQA, AQuA-RAT) for math and logic
- Stage 4 coding logic sources (CodeContests, LogicPro) for English problem-solving and algorithmic logic — not language syntax

See PROJECT_DESIGN.md §4 for the full dataset strategy and license audit policy.

## Project structure

```
model/         Transformer components (manual PyTorch)
tokenizer/     Custom BPE tokenizer
data/          Cleaning, dedup, tokenization, splits, dataloaders
training/      Train loop, mixed precision, checkpoints, resume
evaluation/    Perplexity and task metrics
inference/     FastAPI REST API, terminal chat, sampling
web_search/    Inference-time retrieval (RAG-lite, not training)
configs/       Model/training/data configuration (source of truth)
scripts/       One-off utilities
tests/         CPU unit tests
.github/workflows/ CI/CD (lint, tests, smoke train, deploy gate)
modal_app.py   Modal GPU training + inference serving
```

See **PROJECT_DESIGN.md** for the full architecture, GPU memory estimates, dataset strategy, Modal design, CI/CD design, roadmap, and limitations.

## Quick start (Phase 0 — scaffold only)

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install CPU dependencies for development and testing
pip install -r requirements.txt

# Run unit tests (CPU only)
pytest tests/

# Validate configuration
python scripts/validate_config.py configs/base.yaml

# CPU smoke training (20 steps, tiny config — verifies the training step)
python -m training.train --config configs/base.yaml --steps 20 --device cpu --dry-run
```

## Modal GPU training (cost-controlled)

GPU training runs exclusively on Modal. Default GPU is **T4**; larger GPUs require explicit opt-in.

```bash
# Authenticate Modal (tokens stored in environment, never committed)
modal token new

# Download + prepare a small dataset sample to a Modal Volume
modal run modal_app.py download_data
modal run modal_app.py prepare_data

# Run training stage 1 on T4 (default, 120 min max)
modal run modal_app.py train --stage 1

# Resume from latest checkpoint
modal run modal_app.py train --stage 1 --resume

# Deploy inference endpoint (after CI checks pass)
modal deploy modal_app.py
```

Guardrails: `LLM_GPU` defaults to `t4`; `LLM_MAX_MINUTES` defaults to `120`; GPUs larger than T4 require `ALLOW_LARGE_GPU=1`. Secrets are supplied via Modal secrets — never in code or logs.

## How to start training TEEKSHA

1. Authenticate Modal (tokens are read from the environment, never committed):
   ```bash
   modal token new
   ```
2. Download + prepare a small dataset sample to a Modal Volume:
   ```bash
   modal run modal_app.py download_data --stage 1
   modal run modal_app.py prepare_data --stage 1
   ```
3. Run training stage 1 on T4 (default, 120 min max per job):
   ```bash
   modal run modal_app.py train --stage 1
   ```
4. Resume from the latest checkpoint to continue across jobs:
   ```bash
   modal run modal_app.py train --stage 1 --resume
   ```
5. Deploy the inference endpoint (after CI checks pass):
   ```bash
   modal deploy modal_app.py
   ```

## Modal cost under the $30 free credit

Modal bills the NVIDIA T4 at **$0.59 per GPU-hour** ($0.000164 per billable second). Default GPU is T4, so no larger-GPU opt-in is needed.

| Item | Value |
|---|---|
| Free credit | $30.00 |
| T4 rate | $0.59 / GPU-hour |
| Total T4 hours available | ~50 hours |
| Default max per training job | 120 minutes (2 hours) |
| Approx. stage jobs affordable | ~25 jobs of 2 hours each |

A full pretraining stage is meant to be split across resume-enabled checkpoints, so you can train for many short jobs within the $30 credit rather than one long run. Keep `LLM_GPU=t4` (the default) and do not set `ALLOW_LARGE_GPU=1` unless you explicitly want to spend faster on a larger GPU.

Verify current pricing on the Modal pricing page before launching long runs; rates can change.

## Configuration

`configs/base.yaml` is the source of truth for model size, training hyperparameters, data sources, and tokenizer settings. Every training run records the config hash and random seed for reproducibility.

## Development roadmap

See **PROJECT_DESIGN.md §10** (Phases 0–9). We are currently at **Phase 0**.

## Honesty statement

- No training results or benchmark scores are fabricated.
- No feature is claimed working without a test.
- Web retrieval is inference-time only; it does not modify model weights.
- A 100M-parameter model will not match frontier LLMs; capabilities and limits are reported honestly.

## License

To be added (recommend MIT or Apache-2.0 once dataset licenses are audited).