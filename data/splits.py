"""Train/validation splits and data quality checks (Phase 2).

- Stratified 98/2 train/val split per data source (configurable).
- Fixed random seed for reproducibility.
- Quality checks: token-count stats per source, OOV rate (BPE = 0),
  post-dedup duplication rate, duplication stats.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class QualityReport:
    n_docs: int
    total_chars: int
    mean_chars: float
    median_chars: float
    min_chars: int
    max_chars: int
    duplication_rate: float  # fraction of docs removed by dedup (0..1)
    oov_rate: float          # fraction of tokens not in vocab (BPE => 0.0)
    source: str


def deterministic_hash(text: str) -> str:
    """Stable hash for reproducible shuffling/splitting."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def train_val_split(
    docs: list[str],
    val_fraction: float = 0.02,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Stratified-ish train/val split using a stable hash of each doc.

    Because the hash is content-based, the same doc always lands in the same
    split regardless of order — useful for resuming / re-splitting.
    """
    rng = np.random.default_rng(seed)
    # Hash-based assignment: deterministic, order-independent.
    train: list[str] = []
    val: list[str] = []
    for doc in docs:
        h = int(deterministic_hash(doc), 16) % 10_000
        if h < val_fraction * 10_000:
            val.append(doc)
        else:
            train.append(doc)

    # Shuffle each split independently with the seeded RNG.
    train_idx = rng.permutation(len(train))
    val_idx = rng.permutation(len(val))
    train = [train[i] for i in train_idx]
    val = [val[i] for i in val_idx]
    return train, val


def write_shards(
    docs: list[str],
    output_dir: str | Path,
    prefix: str,
) -> None:
    """Write documents as one-per-line text shards (jsonl-lite)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{prefix}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(doc + "\n" for doc in docs)
    print(f"[splits] wrote {len(docs)} docs -> {path}")


def duplication_rate(before: list[str], after: list[str]) -> float:
    """Fraction of docs removed by deduplication."""
    if not before:
        return 0.0
    return 1.0 - (len(after) / len(before))


def quality_report(
    docs: list[str],
    source: str,
    dup_rate: float = 0.0,
    oov_rate: float = 0.0,
) -> QualityReport:
    """Build a quality report for a set of documents."""
    lengths = [len(d) for d in docs]
    if not lengths:
        stats = {"mean": 0.0, "median": 0.0, "min": 0, "max": 0, "total": 0}
    else:
        arr = np.array(lengths, dtype=np.float64)
        stats = {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "min": int(arr.min()),
            "max": int(arr.max()),
            "total": int(arr.sum()),
        }
    return QualityReport(
        n_docs=len(docs),
        total_chars=int(stats["total"]),
        mean_chars=stats["mean"],
        median_chars=stats["median"],
        min_chars=int(stats["min"]),
        max_chars=int(stats["max"]),
        duplication_rate=dup_rate,
        oov_rate=oov_rate,
        source=source,
    )


def save_quality_report(report: QualityReport, output_dir: str | Path, stage: int) -> None:
    """Persist quality report as JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"quality_stage{stage}_{report.source}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, indent=2)
    print(f"[splits] quality report -> {path}")


def check_oov_rate(tokenizer, texts: Iterable[str], sample: int = 1000) -> float:
    """Estimate out-of-vocab rate on a sample (BPE tokenizers => ~0.0)."""
    from tokenizers import Tokenizer

    if not isinstance(tokenizer, Tokenizer):
        return 0.0
    texts = list(texts)[:sample]
    total_tokens = 0
    oov_tokens = 0
    unk_id = tokenizer.token_to_id("<|unk|>")
    for text in texts:
        ids = tokenizer.encode(text).ids
        total_tokens += len(ids)
        oov_tokens += sum(1 for i in ids if i == unk_id)
    return oov_tokens / total_tokens if total_tokens else 0.0