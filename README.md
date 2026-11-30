# Custom Language Model From Scratch

An independently implemented, decoder-only Transformer language model built with Python and PyTorch, trained in stages on Modal GPUs, served via FastAPI, and extended with inference-time web retrieval.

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