"""
Modal entrypoint for the custom LLM project.

Infrastructure design (see PROJECT_DESIGN.md §5):
- GPU-based training on Modal, default GPU = T4 (cost-controlled).
- Configurable GPU selection via LLM_GPU env / CLI flag.
- Persistent storage via Modal Volumes:
    /checkpoints  -> model weights, optimizer state, RNG state (resume support)
    /datasets     -> raw + tokenized data, tokenizer
- Mixed precision, gradient accumulation, gradient clipping, LR scheduling,
  train/val loss monitoring, automatic checkpointing, resume from checkpoints.
- Secrets handled through Modal Secrets (never hard-coded, never logged).
- Cost guardrails: default T4, max runtime, explicit opt-in for larger GPUs,
  no autoscaling of training jobs.

Usage:
    modal run modal_app.py download_data
    modal run modal_app.py prepare_data
    modal run modal_app.py train --stage 1
    modal run modal_app.py train --stage 1 --resume --max-minutes 60
    modal deploy modal_app.py          # inference endpoint (after CI passes)
"""

import os
import sys

import modal

# ---------------------------------------------------------------------------
# Modal app, image, volumes, secrets
# ---------------------------------------------------------------------------

app = modal.App("custom-llm")

# Build image: Debian slim + PyTorch (CUDA 12.1) + project dependencies.
# Pin versions for reproducibility; regenerate image when requirements change.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.3.0,<3.0",
        "tokenizers>=0.19.0,<0.20.0",
        "datasets>=2.18.0,<3.0.0",
        "numpy>=1.24.0,<2.0.0",
        "pyyaml>=6.0.1",
        "pydantic>=2.5.0",
        "tqdm>=4.66.0",
        "langdetect>=1.0.9",
        "datasketch>=1.5.6",
        "fastapi>=0.105.0",
        "uvicorn>=0.28.0",
        "python-multipart>=0.0.9",
        "beautifulsoup4>=4.12.0",
    )
    # Add repo on the image so functions can import project modules.
    .add_local_dir(".", remote_path="/root/custom-llm")
    .workdir("/root/custom-llm")
)

# Persistent volumes. Survive across deployments/function runs.
checkpoints_vol = modal.Volume.from_name("llm-checkpoints", create_if_missing=True)
datasets_vol = modal.Volume.from_name("llm-datasets", create_if_missing=True)

# Modal platform authentication is injected automatically from Modal secrets;
# we do not read MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in code.
modal_secret = modal.Secret.from_name("modal-auth")

# ---------------------------------------------------------------------------
# Cost guardrails
# ---------------------------------------------------------------------------

ALLOWED_GPUS = {"t4", "l4", "a10g", "a100"}
DEFAULT_GPU = "t4"
DEFAULT_MAX_MINUTES = 120


def _resolve_gpu(requested_gpu: str | None) -> str:
    """Resolve GPU with cost guardrails.

    Larger than T4 requires explicit opt-in via ALLOW_LARGE_GPU=1.
    Falls back to DEFAULT_GPU when the request is invalid or missing.
    """
    gpu = (requested_gpu or os.environ.get("LLM_GPU") or DEFAULT_GPU).lower()
    if gpu not in ALLOWED_GPUS:
        gpu = DEFAULT_GPU
    if gpu != DEFAULT_GPU and os.environ.get("ALLOW_LARGE_GPU", "0") not in {"1", "true", "yes"}:
        print(f"[guardrail] GPU '{gpu}' requires ALLOW_LARGE_GPU=1; falling back to '{DEFAULT_GPU}'.")
        gpu = DEFAULT_GPU
    return gpu


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    volumes={"/datasets": datasets_vol},
    cpu=True,
    timeout=60 * 60,
    secrets=[modal_secret],
)
def download_data(stage: int = 1, max_items_per_source: int | None = None):
    """Download dataset samples for a stage into /datasets (raw shards).

    Logs source names, licenses, and sizes. No training happens here.
    """
    from data.sources import download_stage

    print(f"[download_data] stage={stage} max_items_per_source={max_items_per_source}")
    download_stage(stage=stage, data_dir="/datasets/raw", max_items_per_source=max_items_per_source)
    datasets_vol.commit()
    print("[download_data] done. Raw shards committed to /datasets volume.")


@app.function(
    image=image,
    volumes={"/datasets": datasets_vol},
    cpu=True,
    timeout=60 * 60,
    secrets=[modal_secret],
)
def prepare_data(stage: int = 1):
    """Clean, deduplicate, train tokenizer, split train/val, write shards.

    Runs entirely on CPU. Outputs live in /datasets/processed and /datasets/tokenizer.
    """
    from scripts.prepare_data import run_prepare

    print(f"[prepare_data] stage={stage}")
    run_prepare(stage=stage, data_dir="/datasets", out_dir="/datasets/processed")
    datasets_vol.commit()
    print("[prepare_data] done. Processed shards + tokenizer committed.")


@app.function(
    image=image,
    volumes={
        "/checkpoints": checkpoints_vol,
        "/datasets": datasets_vol,
    },
    gpu=lambda: _resolve_gpu(None),  # resolved at call time via env / default T4
    timeout=lambda: int(os.environ.get("LLM_MAX_MINUTES", str(DEFAULT_MAX_MINUTES))) * 60,
    secrets=[modal_secret],
)
def train(
    stage: int = 1,
    config: str = "configs/base.yaml",
    resume: bool = False,
    max_minutes: int = DEFAULT_MAX_MINUTES,
):
    """Run one training stage on GPU.

    Features: mixed precision, gradient accumulation, gradient clipping, cosine
    LR schedule with warmup, train/val loss monitoring, checkpoint every
    save_every steps, resume from /checkpoints/<stage>/latest.pt.
    """
    import torch

    gpu = _resolve_gpu(os.environ.get("LLM_GPU"))
    print(f"[train] stage={stage} config={config} resume={resume} gpu={gpu} max_minutes={max_minutes}")
    print(f"[train] torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[train] device={torch.cuda.get_device_name(0)}")

    from training.trainer import run_stage

    run_stage(
        stage=stage,
        config_path=config,
        resume=resume,
        checkpoints_dir="/checkpoints",
        datasets_dir="/datasets/processed",
        max_minutes=max_minutes,
        device="cuda",
    )
    checkpoints_vol.commit()
    print("[train] done. Checkpoints committed to /checkpoints volume.")


@app.function(
    image=image,
    volumes={
        "/checkpoints": checkpoints_vol,
        "/datasets": datasets_vol,
    },
    gpu=lambda: _resolve_gpu(None),
    timeout=60 * 60,
    secrets=[modal_secret],
)
def evaluate(stage: int = 1, checkpoint: str | None = None, config: str = "configs/base.yaml"):
    """Run evaluation suite on a checkpoint; write metrics JSON to /checkpoints."""
    from evaluation.run_eval import run_evaluation

    print(f"[evaluate] stage={stage} checkpoint={checkpoint or 'latest'}")
    run_evaluation(
        stage=stage,
        checkpoint=checkpoint,
        config_path=config,
        checkpoints_dir="/checkpoints",
        datasets_dir="/datasets/processed",
    )
    checkpoints_vol.commit()
    print("[evaluate] done. Metrics committed.")


# ---------------------------------------------------------------------------
# Inference endpoint (FastAPI, served via Modal ASGI app)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    volumes={
        "/checkpoints": checkpoints_vol,
        "/datasets": datasets_vol,
    },
    gpu=lambda: _resolve_gpu(None),
    timeout=60 * 60,
    secrets=[modal_secret],
    allow_concurrent_inputs=10,
)
@modal.asgi_app
def serve():
    """FastAPI inference endpoint.

    Endpoints: POST /generate, POST /chat, GET /health, GET /models.
    Conversation history kept per conversation_id; sampling configurable.
    Loads checkpoint from /checkpoints volume at cold start.
    """
    from inference.api import build_app

    print("[serve] building FastAPI app ...")
    return build_app(
        checkpoints_dir="/checkpoints",
        datasets_dir="/datasets",
    )


# ---------------------------------------------------------------------------
# Local entry point (also allows `python modal_modal.py ...` outside Modal)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Running directly executes the Modal app in the local environment when
    # the Modal CLI is not available; mostly used for import validation.
    print("modal_app module loaded. Use the Modal CLI: modal run / modal deploy")