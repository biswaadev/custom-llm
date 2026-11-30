# Custom Language Model From Scratch — Project Design & Analysis

**Status:** Phase 0 — Requirements analysis & architecture design (first deliverable).  
**Target:** Independent, decoder-only Transformer LLM (~50M–100M params initially), trained in stages, with web retrieval, FastAPI inference, Modal GPU training, and GitHub CI/CD.  
**Location:** Repository root `/root` (not yet a git repo — initialize in Phase 0).  
**Model name:** TIKSHA (TIK = small yet efficient; SHA = the binary stuff).

---

## 1. Requirements Analysis

### Primary objective
Build a genuinely trainable, independently implemented conversational language model that:
- Understands natural English and generates fluent conversation.
- Follows instructions and answers questions.
- Shows logical reasoning and problem-solving behavior.
- Understands concepts, context, and word relationships.
- Answers general-knowledge questions.
- Explains programming concepts / code logic without relying on memorized syntax.
- Produces coherent responses (not random text).

### Design focus: math, coding logic, and problem solving
The model is optimized for general problem-solving logic and mathematics, not for fluency in any one programming language. It learns to reason through math word problems, logic puzzles, and code-concept explanations. Language-specific syntax is deliberately excluded from training data; syntax is taught through documentation and reference material at inference time instead. This keeps training data focused on reasoning patterns rather than rote memorization of syntax.

**Focus:** language understanding, reasoning, conversational intelligence — not a coding-specialized model.

### Non-goals (explicit)
- Do **not** match GPT-4 / Claude / Llama-3 capability with a 100M-parameter model.
- Do **not** fabricate training results or benchmark scores.
- Do **not** claim features work without testing them.
- Do **not** confuse web retrieval with model training (retrieval is inference-time only).
- Do **not** launch expensive GPU workloads without explicit configuration/approval.

### Success criteria (measurable, honest)
- Model trains without divergence; loss decreases on train and val splits.
- Generated text is grammatically coherent and on-topic (qualitative + human review).
- Instruction-following and reasoning behaviors improve across stages (qualitative + task prompts).
- Web retrieval answers cite retrieved context and distinguish it from internal knowledge.
- Every training run is reproducible from saved config + random seed.
- CI runs on CPU only; GPU training is opt-in via Modal with cost guardrails.

---

## 2. Proposed Model Architecture

### 2.1 High-level choice
**Decoder-only Transformer** (GPT-style), pre-norm, causal self-attention, implemented manually in PyTorch where practical. Libraries used only for: tokenizer training (`tokenizers`), data handling (`datasets`), serving (`FastAPI`), infrastructure (`Modal`).

### 2.2 Initial target configuration (~95M parameters, tied embeddings)

| Component | Setting | Rationale |
|---|---|---|
| Architecture | Decoder-only Transformer, pre-norm | GPT-like; pre-norm stabilizes small-model training |
| Vocab size | 32,000 (custom BPE) | Sufficient for English; keeps embedding matrix ~25M params |
| d_model | 768 | Standard small-LLM width |
| n_layers | 10 | Depth/width trade-off for ~100M budget |
| n_heads | 12 | head_dim = 64; 768 / 12 = 64 |
| max_seq_len | 2,048 | Usable context for conversation + retrieval |
| Positional encoding | RoPE (theta = 10,000) | Better extrapolation than learned/sinusoidal; manual impl |
| Normalization | RMSNorm | Fewer params than LayerNorm, stable in practice |
| Attention bias | False | Modern LLM convention; negligible quality cost |
| FFN | SwiGLU, hidden_dim = int(2/3 × 4 × d_model) = 2,048 | GPT-style capacity with gated activation |
| Dropout | 0.1 | Regularization for small data |
| Weight tying | Embedding ↔ output head shared | Saves ~25M params; standard in small LLMs |
| Final norm | RMSNorm | Stabilizes logits |
| Attention kernel | FlashAttention via torch SDPA (optional) | O(seq) activation memory vs O(seq²); enables longer contexts |
| Objective | Causal cross-entropy (next-token) | Standard language modeling |

### 2.3 Parameter budget (estimate)

| Component | Parameters |
|---|---|
| Token embeddings (tied with output head) | 32,000 × 768 ≈ 24.6M |
| Per layer: QKV (3 × 768²) + attn out (768²) | ≈ 2.36M |
| Per layer: SwiGLU FFN (3 × 768 × 2,048) | ≈ 4.72M |
| Per layer: 2× RMSNorm (≈ 1.5K) | negligible |
| Per layer total | ≈ 7.08M |
| 10 layers | ≈ 70.8M |
| Final RMSNorm | ≈ 0.001M |
| **Total (tied)** | **≈ 95.4M** |

Without weight tying, add another ~24.6M (~120M). Tying is on by default; overridable in config.

### 2.4 Scaling path (same code, different config)

| Tier | d_model | layers | heads | seq_len | Est. params (tied) |
|---|---|---|---|---|---|
| Initial | 768 | 10 | 12 | 2,048 | ~95M |
| Scale 1 | 1,024 | 24 | 16 | 2,048 | ~350M |
| Scale 2 | 1,536 | 32 | 24 | 4,096 | ~1.0B |

All scaling controlled by `configs/*.yaml`; no code changes required.

### 2.5 Components implemented manually (PyTorch)
- Token embedding + output head (linear, tied weights)
- RoPE rotary positional embeddings (manual sin/cos rotation)
- Multi-head causal self-attention (manual QKV projections, scaled dot-product, causal mask)
- **FlashAttention via `torch.nn.functional.scaled_dot_product_attention` (optional)** — selects FlashAttention / MemoryEfficientAttention kernel on CUDA; avoids materializing the full attention matrix; manual attention as fallback
- SwiGLU feed-forward network (manual gating: `swish(xW1) ⊙ (xW3)`, then `W2`)
- RMSNorm (manual)
- Residual connections (pre-norm: `x + sublayer(norm(x))`)
- Transformer block (stack of above)
- Language modeling output head (tied linear + log-softmax via cross-entropy)
- Training loop (optimizer, scheduler, grad accumulation, clipping, checkpointing)

### 2.6 Design rationale (key decisions)
- **RoPE over learned embeddings**: relative position inductive bias, better length generalization, no position-id table to store.
- **Pre-norm RMSNorm**: stabilizes training of small models; LayerNorm alternative available via config flag.
- **SwiGLU**: outperforms GeLU/ReLU in similar-size models with modest parameter overhead.
- **Weight tying**: cuts ~25M params with minimal quality loss at this scale.
- **No attention bias**: matches Llama-style convention; reduces compute slightly.
- **Gradient checkpointing**: required to fit seq 2,048 on consumer GPUs (see §3).

---

## 3. GPU Memory Requirements & Cost Control

### 3.1 Memory breakdown (fp16/bf16 mixed precision, AdamW)

For a ~95M model:
- Model weights (fp16): ~190 MB
- FP32 master weights (AdamW): ~380 MB
- Adam states (momentum + variance, fp32): ~760 MB
- Gradients (fp32): ~380 MB
- **Optimizer + weights + grads baseline: ~1.7 GB**

Activations dominate at long sequences. The causal attention probability matrix costs:
`batch × heads × seq² × 2 bytes (fp16)`

At seq = 2,048, heads = 12: **~100 MB per batch item** fp16 (before backward). With gradient checkpointing, most activations are recomputed, cutting activation memory roughly in half at the cost of ~20–30% compute.

**FlashAttention** (optional, via `use_flash_attention` config flag) replaces the explicit attention matrix with `torch.nn.functional.scaled_dot_product_attention`, which on CUDA selects the FlashAttention / MemoryEfficientAttention kernel. This reduces attention activation memory from O(seq²) to roughly O(seq), making seq 2,048+ feasible on smaller GPUs without gradient checkpointing.

### 3.2 Feasible configurations per GPU (estimates, mixed precision + checkpointing)

| GPU | VRAM | seq_len | per-device batch | grad. accum. | effective batch | Notes |
|---|---|---|---|---|---|---|
| T4 | 16 GB | 1,024 | 1 | 8–16 | 8–16 | Default for cost-controlled runs |
| T4 | 16 GB | 2,048 | 1 | 8–16 | 8–16 | Feasible with checkpointing |
| L4 / A10G | 24 GB | 2,048 | 2–4 | 4–8 | 8–32 | Good mid-tier |
| A100 | 40/80 GB | 2,048 | 8–16 | 2–4 | 16–64 | Throughput-oriented |

### 3.3 Cost-control rules (enforced in Modal app, §5)
1. **Default GPU is T4.** Anything larger requires explicit opt-in.
2. **Max runtime default 120 minutes** per training job; extend only with explicit flag.
3. **Gradient accumulation** keeps effective batch stable while per-device batch stays small.
4. **Mixed precision (bf16 on Ampere+, fp16 elsewhere)** reduces weight/activation memory.
5. **Gradient checkpointing on by default** for seq ≥ 1,024.
6. **No auto-scaling expensive GPUs.** Modal functions specify fixed GPU; no `min_containers` on training jobs.
7. All runs print estimated VRAM and cost tier before starting; secrets never logged.

---

## 4. Dataset Strategy

### 4.1 Principles
- Legally accessible, appropriately licensed only.
- Start with manageable, high-quality data; scale gradually.
- No blind massive downloads. Each dataset has a size cap and a purpose.
- Train / validation split per stage; quality checks before training.

### 4.2 Stage → dataset mapping

| Stage | Purpose | Candidate sources (license) | Size cap | Notes |
|---|---|---|---|---|
| 1 Pretraining | English grammar, vocab, context | TinyStories (MIT), Project Gutenberg (PD), Wikipedia sample (CC-SA), Common Pile v0.1 wikimedia (CC-BY-SA / PD), OpenWebText sample (check) | ≤ 500M tokens initially | Mix of fiction + non-fiction + simple stories |
| 2 Reasoning | Logic, math, common sense | GSM8K (MIT), MATH (MIT), StrategyQA (CC-BY-4.0), BIG-Bench Hard (MIT), TheoremQA (MIT), AQuA-RAT (Apache-2.0) | ≤ 500k examples | Structured problems with chain-of-thought style |
| 3 Instruction FT | Follow instructions, chat | OpenAssistant/oasst1 (Apache-2.0), Dolly-15k (Databricks permissive), FLAN collection (CC) | ≤ 200k examples | Conversational (user/assistant) format |
| 4 Programming | Concepts, code logic (not syntax memorization) | Small permissive samples: Python docs (BSD), StackExchange snippets where license permits, synthetic concept explanations | ≤ 100k examples | Explanation-focused, not code completion at scale |
| 5 Reading comprehension | Context understanding | SQuAD (CC), QuAC, RACE sample | ≤ 200k examples | QA over provided passages |

> Licenses must be re-verified at download time; scripts log the license of each source. If a source license is unclear, it is excluded.

### 4.3 Processing pipeline
1. **Download** to Modal Volume `/datasets` (raw shards).
2. **Clean:** whitespace normalization, remove control chars, strip PII-ish patterns (emails/phones), length filter (min 10 chars, max `max_seq_len` tokens after tokenization), repetition filter (no > 30% repeated n-grams), language-ID filter (English only, via `langdetect`/`fasttext`).
3. **Deduplicate:** MinHash LSH over 13-grams (via `datasketch`) across the whole pretrain corpus; near-dup removal keeps one copy.
4. **Tokenize:** custom BPE trained with `tokenizers` on a stratified sample of the pretrain corpus; vocab 32,000; save tokenizer to `/datasets/tokenizer`.
5. **Split:** 98% train / 2% validation, stratified per source; shuffle with fixed seed.
6. **Quality checks:** token-count stats per source, OOV rate = 0 (BPE covers all), val perplexity sanity baseline, duplication rate < 5% post-dedup, toxicity spot-check (optional, keyword-based).

### 4.4 Tokenizer plan
- Train BPE (HuggingFace `tokenizers` `BpeTrainer`) on ~10M-token sample spanning all pretrain sources.
- Special tokens: `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|unk|>`.
- Save as `tokenizer.json`; loader wraps it with encode/decode and truncation/padding helpers.
- Vocab size 32,000 matches `configs/base.yaml`.

---

## 5. Modal Infrastructure Design

### 5.1 Layout (`modal_app.py`)
```text
app = modal.App("custom-llm")
image  = Debian slim + PyTorch (cu121) + tokenizers + datasets + pyyaml + pydantic + fastapi + uvicorn
volumes:
  /checkpoints  -> modal.Volume "llm-checkpoints"  (model weights, optimizer, RNG state)
  /datasets     -> modal.Volume "llm-datasets"     (raw + tokenized data, tokenizer)
secrets:
  MODAL_TOKEN_ID / MODAL_TOKEN_SECRET (Modal platform auth, injected automatically)
```

### 5.2 Functions

| Function | GPU | Purpose |
|---|---|---|
| `download_data` | CPU | Download dataset samples to `/datasets`, log sizes & licenses |
| `prepare_data` | CPU | Clean, dedup, train tokenizer, build train/val shards |
| `train` | configurable (default T4) | Run one training stage; mixed precision; grad accumulation; clipping; cosine LR; checkpoint every N steps; resume from `/checkpoints/<stage>/latest.pt`; log train/val loss |
| `evaluate` | T4 | Run eval suite on a checkpoint; write metrics to `/checkpoints/<stage>/eval.json` |
| `serve` (asgi) | T4 | FastAPI inference endpoint (REST + /chat) |
| `chat` | T4 (interactive) | Terminal-style chat through Modal (optional) |

### 5.3 Training function contract
```python
@app.function(
    image=image,
    volumes={"/checkpoints": ckpt_vol, "/datasets": data_vol},
    gpu=os.environ.get("LLM_GPU", "t4"),          # configurable; default t4
    timeout=int(os.environ.get("LLM_MAX_MINUTES", "120")) * 60,
    secrets=[modal.Secret.from_name("modal-auth")],
)
def train(stage: int = 1, config: str = "configs/base.yaml",
          resume: bool = False, max_minutes: int = 120): ...
```
- Reads config; prints GPU/VRAM estimate and cost tier before compute.
- `resume=True` loads latest checkpoint (weights + optimizer + RNG + step counter) for exact reproducibility.
- Saves checkpoint every `save_every` steps + final; each checkpoint includes config hash for version tracking.

### 5.4 Guardrails (enforced in code)
- `ALLOWED_GPUS = {"t4": default, "l4": opt-in, "a10g": opt-in, "a100": opt-in}`; opt-in requires env `ALLOW_LARGE_GPU=1`.
- Max minutes hard-coded default; no background long-running training.
- Secrets injected via Modal `Secret`; never `print()`ed or logged.
- No `min_containers` / autoscaling on training functions.

---

## 6. GitHub CI/CD Design

### 6.1 Workflows

| File | Trigger | Purpose |
|---|---|---|
| `.github/workflows/ci.yml` | push / PR | Lint, type-check, unit tests (CPU), config validation, dataset dry-run, CPU smoke training, Modal app import check |
| `.github/workflows/train.yml` | `workflow_dispatch` | Manual GPU training on Modal (separate from deploy); inputs: gpu, stage, minutes |
| (deploy within ci.yml) | push to `main` after checks pass | Deploy inference endpoint via `modal deploy` |

### 6.2 CI job sequence
1. **lint** — `ruff check .`
2. **typecheck** — `mypy model/ tokenizer/ data/ training/ inference/ web_search/`
3. **unit-tests** — `pytest tests/` on CPU (tokenizer, RoPE, attention shapes, RMSNorm, SwiGLU, config loading)
4. **validate-config** — load `configs/base.yaml` with pydantic schema; fail on invalid values
5. **dataset-dry-run** — `scripts/prepare_data.py --dry-run --sample 1000` (validates cleaning/dedup logic without full download)
6. **smoke-train** — `python -m training.train --config configs/smoke.yaml --steps 20 --device cpu` (tiny model, verifies end-to-end training step)
7. **modal-validate** — `python -c "import modal_app"` + `modal --version` (validates app structure; no secrets needed)
8. **deploy** (main only, needs secrets) — `modal deploy modal_app.py` (inference endpoint); secrets never in logs

### 6.3 Separation of concerns
- **CI (ci.yml)**: runs on every push/PR, CPU-only, free, gating.
- **Training (train.yml)**: manual dispatch only, runs on Modal GPU, uses `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` from GitHub Secrets; never triggers on normal pushes.
- **Deployment**: separate job in ci.yml, runs only on `main` after all checks pass.

### 6.4 Secret handling
- GitHub Secrets: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`.
- Workflows mask secrets (`::add-mask::` not needed; GitHub Actions masks by default) and never echo them.
- Modal secrets referenced by name, never embedded in YAML.

---

## 7. Model Inference System

### 7.1 Interface (`inference/`)
- **REST API (FastAPI):**
  - `POST /generate` — prompt → completion (temperature, top-p, top-k, max_tokens, seed)
  - `POST /chat` — message + conversation id → assistant reply (history stored per id)
  - `GET /health`, `GET /models`, `GET /conversations/{id}`
- **Interactive terminal chat:** `python -m inference.chat --checkpoint ...` — REPL with history, configurable sampling.
- **Checkpoint loading:** loads `latest.pt` or a named checkpoint from local path or Modal Volume; validates config hash matches.
- **Sampling:** temperature scaling, top-k, top-p (nucleus), greedy fallback; `max_tokens` cap; repetition penalty optional.
- **Concurrency:** FastAPI/uvicorn handles multiple requests; model inference is single-threaded per GPU by default (queue if busy); batching noted as future work.

### 7.2 Conversation history
- In-memory dict keyed by `conversation_id`; optional persistence to JSON file.
- System prompt supported; history trimmed to fit `max_seq_len` (truncate oldest turns).

---

## 8. Web Knowledge Integration (RAG-lite, separate package)

### 8.1 Flow (`web_search/`)
1. **Receive question.**
2. **Router** (small classifier or keyword heuristic): decides if external info is needed (e.g., questions about recent events, specific facts, "according to...").
3. **Search:** query a search provider (abstraction layer; default DuckDuckGo HTML free tier; optional Brave/Serper via secret).
4. **Retrieve:** fetch top-N results, extract text (readability-style), filter by relevance.
5. **Summarize:** condense retrieved snippets into context (bounded by context window).
6. **Answer:** model generates response using retrieved context + internal knowledge.
7. **Distinguish:** answers explicitly mark retrieved facts ("According to the search results…") vs internal knowledge; include source URLs/citations.

### 8.2 Important boundary
- Web retrieval happens **at inference time only**. It does **not** modify model weights and is **not** training.
- Provider terms of service and rate limits respected; search queries logged without user PII.

---

## 9. Project Structure

```
/root
├── PROJECT_DESIGN.md        # this document
├── README.md                # setup, roadmap, usage
├── requirements.txt         # pinned dependencies
├── .gitignore
├── modal_app.py             # Modal app entrypoint (train, serve, download)
├── configs/
│   └── base.yaml            # model + training + data config (source of truth)
├── model/                   # Transformer components (PyTorch, manual)
│   ├── __init__.py
│   ├── config.py            # ModelConfig dataclass (pydantic)
│   ├── embeddings.py        # token embeddings, tied output head
│   ├── rope.py              # RoPE positional encoding
│   ├── attention.py         # multi-head causal self-attention
│   ├── ffn.py               # SwiGLU feed-forward
│   ├── norms.py             # RMSNorm (+ optional LayerNorm)
│   ├── block.py             # Transformer block (pre-norm residual)
│   ├── transformer.py       # full decoder stack
│   └── lm_head.py           # language modeling head + cross-entropy
├── tokenizer/               # custom BPE tokenizer
│   ├── __init__.py
│   └── train_tokenizer.py   # trains + saves tokenizer.json
├── data/                    # dataset pipeline
│   ├── __init__.py
│   ├── sources.py           # dataset URLs + licenses
│   ├── cleaning.py          # cleaning, filtering, dedup
│   ├── tokenize.py          # encode datasets, save shards
│   ├── splits.py            # train/val split, quality checks
│   └── dataloader.py        # streaming/cached PyTorch DataLoader
├── training/                # training loop
│   ├── __init__.py
│   ├── trainer.py           # train/eval loop, mixed precision, checkpointing
│   ├── scheduler.py         # cosine LR with warmup
│   ├── checkpoint.py        # save/load + resume + config hash
│   └── losses.py            # causal cross-entropy
├── evaluation/              # eval suite
│   ├── __init__.py
│   ├── metrics.py           # perplexity, accuracy
│   ├── tasks.py             # reasoning/instruction/reading-comprehension prompts
│   └── run_eval.py          # evaluate checkpoint, write metrics JSON
├── inference/               # API + chat
│   ├── __init__.py
│   ├── api.py               # FastAPI app
│   ├── chat.py              # terminal chat REPL
│   ├── sampling.py          # temperature / top-p / top-k
│   └── generate.py          # token generation loop
├── web_search/              # inference-time retrieval
│   ├── __init__.py
│   ├── router.py            # needs-external-info decision
│   ├── search.py            # provider abstraction
│   ├── retrieve.py          # fetch + extract + filter
│   ├── summarize.py         # context compression
│   └── rag.py               # end-to-end question → answer with citations
├── scripts/                 # one-off utilities
│   ├── __init__.py
│   ├── prepare_data.py      # download → clean → dedup → tokenize → split
│   └── validate_config.py   # config schema check
├── tests/                   # unit tests (CPU)
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_model_components.py
│   ├── test_tokenizer.py
│   └── test_training_smoke.py
└── .github/
    └── workflows/
        ├── ci.yml           # CI: lint, tests, smoke train, deploy gate
        └── train.yml        # manual-dispatch Modal GPU training
```

---

## 10. Development Roadmap

| Phase | Goal | Exit criteria |
|---|---|---|
| **0** | Scaffold repo, configs, Modal app skeleton, CI workflows, this design doc | Repo builds; `import modal_app` works; CI lint passes |
| **1** | Core model components (embeddings, RoPE, attention, SwiGLU FFN, RMSNorm, blocks, LM head) + unit tests | All component unit tests pass on CPU; forward pass shapes correct; causal mask enforced |
| **2** | Data pipeline: download, clean, dedup, tokenize, splits, quality checks | Tokenizer trains on sample; train/val shards produced; duplication < 5%; quality checks pass |
| **3** | Training loop: mixed precision, grad accumulation, clipping, cosine LR, checkpoints, resume | CPU smoke train runs 20 steps without NaN; checkpoint save/load + resume reproduces step counter |
| **4** | Stage 1 pretraining on small data (Modal T4, short run) | Loss decreases monotonically; val loss within 5% of train; qualitative generations coherent |
| **5** | Stage 2 reasoning + Stage 3 instruction fine-tuning | Instruction-following and reasoning prompts improve vs stage 1 (qualitative review) |
| **6** | Evaluation suite: perplexity + task metrics (reasoning, instruction, reading comp) | Metrics JSON written per checkpoint; no fabricated scores; honest reporting |
| **7** | Inference: FastAPI REST + terminal chat, sampling, history, checkpoint loading | `/generate` and `/chat` return coherent responses; terminal REPL works |
| **8** | Web retrieval system: router → search → summarize → answer with citations | Answers distinguish retrieved vs internal knowledge; citations included |
| **9** | CI/CD hardening: deploy gate, branch protection, docs, reproducibility checklist | CI deploys endpoint to Modal on `main`; every run tagged with config hash + seed |

---

## 11. Technical Limitations & Risks

| Risk | Impact | Mitigation |
|---|---|---|
| **Capacity ceiling** — 100M params cannot reason like frontier models | Modest reasoning; possible hallucinations | Set honest expectations; evaluation reports limits; scale path in config only |
| **Low loss ≠ intelligence** | Risk of overclaiming | Evaluation stage separate from training; qualitative review required; no benchmark fabrication |
| **Data quality limits everything** | Garbage in → garbage out | Strict cleaning/dedup/quality checks; small curated data first; licenses verified |
| **GPU cost** | Expensive if uncontrolled | Default T4; max runtime; explicit opt-in for larger GPUs; CPU smoke tests first |
| **Attention memory at seq 2,048** | OOM on small GPUs | Gradient checkpointing; per-device batch = 1; accumulation for effective batch |
| **No RLHF / preference tuning** | Instruction following may be brittle | Stage 3 instruction FT on conversational data; acceptable for v1 |
| **Small context window (2,048)** | Long documents not fully supported | Retrieval summarizes to fit; longer context is a future scale option |
| **Reproducibility across CUDA/drivers** | Bit-exact resumes hard | Save RNG state + config hash + seed; document environment (PyTorch/CUDA versions) |
| **Web retrieval ToS / rate limits** | Search may fail or be blocked | Provider abstraction; fallback to "no external info available"; respect rate limits |
| **Modal volume persistence** | Checkpoints survive but volumes have costs | Checkpoints small (~200 MB fp16); lifecycle policy noted in README |

---

## 12. Immediate Next Steps

1. Initialize git repo and commit Phase 0 scaffold (this design + configs + CI + Modal stub).
2. Phase 1: implement `model/` components + unit tests.
3. Phase 2: implement `data/` pipeline on a TinyStories + Wikipedia sample.

This design is the contract for all subsequent implementation. Changes to architecture, data sources, or infrastructure require an update to this document before code changes.