"""End-to-end data preparation pipeline (Phase 2).

Stages:
  1. Download dataset samples for a training stage (to /datasets/raw).
  2. Clean + filter + deduplicate (to /datasets/processed/cleaned).
  3. Train custom BPE tokenizer (to /datasets/tokenizer).
  4. Tokenize cleaned docs into shards (to /datasets/processed/tokenized).
  5. Train/val split + quality reports (to /datasets/processed/splits).

Usage:
    python scripts/prepare_data.py --stage 1 --data-dir data/raw --out-dir data/processed
    python scripts/prepare_data.py --dry-run --sample 1000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import yaml

# Allow `from data....` imports when this script is executed directly
# (e.g. `python scripts/prepare_data.py`).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.cleaning import CleaningConfig, clean_documents
from data.sources import get_stage_sources, total_items_for_stage
from data.splits import (
    check_oov_rate,
    duplication_rate,
    quality_report,
    save_quality_report,
    train_val_split,
    write_shards,
)
from data.tokenize import (
    encode,
    train_tokenizer,
)

try:
    from datasets import load_dataset  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    load_dataset = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _iter_source_texts(source, data_dir: Path, max_items: int) -> Iterable[str]:
    """Yield raw text documents from a declared DataSource."""
    if load_dataset is None:
        raise RuntimeError("`datasets` library is required to download data.")
    print(f"[prepare_data] loading {source.name} ({source.url}) ...")
    ds = load_dataset(
        source.url,
        source.config,
        split=source.split,
        cache_dir=str(data_dir / "cache"),
    )
    count = 0
    for example in ds:
        text = example.get(source.text_field, "")
        if isinstance(text, str) and text.strip():
            yield text
            count += 1
            if count >= max_items:
                break
    print(f"[prepare_data] {source.name}: yielded {count} documents")


def _load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def download_stage(stage: int, data_dir: str | Path, max_items_per_source: int | None = None) -> None:
    """Step 1: download raw samples for a stage."""
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    sources = get_stage_sources(stage)
    print(f"[prepare_data] stage={stage} sources={len(sources)}")
    for source in sources:
        limit = max_items_per_source or source.max_items
        texts = list(_iter_source_texts(source, raw_dir, limit))
        # Persist raw docs as one-per-line file per source.
        out_path = raw_dir / f"{source.name}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.writelines(doc + "\n" for doc in texts)
        print(f"[prepare_data] {source.name}: {len(texts)} docs -> {out_path}")


def prepare_cleaned(
    stage: int,
    data_dir: str | Path,
    out_dir: str | Path,
    config: dict,
) -> tuple[list[str], CleaningConfig]:
    """Step 2: clean, filter, deduplicate raw docs."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    cleaned_dir = out_dir / "cleaned"
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = config.get("data", {})
    cfg = CleaningConfig(
        min_chars=data_cfg.get("min_chars", 10),
        max_chars_per_doc=data_cfg.get("max_chars_per_doc", 20_000),
        dedup_ngram=data_cfg.get("dedup_ngram", 13),
        dedup_jaccard_threshold=data_cfg.get("dedup_jaccard_threshold", 0.85),
        language=data_cfg.get("language", "en"),
        repetition_max_ratio=0.30,
    )

    sources = get_stage_sources(stage)
    all_docs: list[str] = []
    before_counts = {}
    for source in sources:
        raw_path = data_dir / "raw" / f"{source.name}.txt"
        if not raw_path.exists():
            print(f"[prepare_data] WARNING: {raw_path} missing; skipping {source.name}")
            continue
        with open(raw_path, "r", encoding="utf-8") as f:
            docs = [line.rstrip("\n") for line in f if line.strip()]
        before_counts[source.name] = len(docs)
        all_docs.extend(docs)

    print(f"[prepare_data] total raw docs: {len(all_docs)}")
    cleaned = clean_documents(all_docs, cfg, dedup=True)
    dup_rate = duplication_rate(all_docs, cleaned)
    print(f"[prepare_data] after cleaning+dedup: {len(cleaned)} docs (dup_rate={dup_rate:.4f})")

    # Persist cleaned docs.
    write_shards(cleaned, cleaned_dir, f"stage{stage}_cleaned")
    return cleaned, cfg


def train_and_save_tokenizer(
    cleaned_docs: list[str],
    data_dir: str | Path,
    out_dir: str | Path,
    config: dict,
    stage: int,
) -> object:
    """Step 3: train custom BPE tokenizer on a stratified sample."""
    data_cfg = config.get("data", {})
    vocab_size = data_cfg.get("tokenizer_vocab", 32_000)

    tokenizer_dir = Path(out_dir) / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    # Train on a sample (first N docs) to keep it fast; vocab is global.
    sample = cleaned_docs[: min(len(cleaned_docs), 50_000)]
    print(f"[prepare_data] training BPE tokenizer vocab={vocab_size} on {len(sample)} docs")
    tokenizer = train_tokenizer(sample, vocab_size, tokenizer_dir / "tokenizer.json")

    # Report OOV rate on a held-out sample of cleaned docs.
    oov_sample = cleaned_docs[min(len(cleaned_docs), 50_000): min(len(cleaned_docs), 60_000)]
    oov_rate = check_oov_rate(tokenizer, oov_sample) if oov_sample else 0.0
    print(f"[prepare_data] tokenizer OOV rate (sample) = {oov_rate:.6f}")
    return tokenizer


def tokenize_and_split(
    cleaned_docs: list[str],
    tokenizer,
    stage: int,
    data_dir: str | Path,
    out_dir: str | Path,
    config: dict,
) -> None:
    """Step 4 & 5: tokenize cleaned docs into shards, then train/val split + quality."""
    data_cfg = config.get("data", {})
    seq_len = config.get("training", {}).get("seq_len", 2048)
    val_split = data_cfg.get("val_split", 0.02)
    shuffle_seed = data_cfg.get("shuffle_seed", 42)

    tokenized_dir = Path(out_dir) / "tokenized"
    splits_dir = Path(out_dir) / "splits"
    tokenized_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Tokenize all cleaned docs into one shard file (one doc per line of ids).
    tokenized_path = tokenized_dir / f"stage{stage}_tokenized.txt"
    with open(tokenized_path, "w", encoding="utf-8") as f:
        for doc in cleaned_docs:
            ids = encode(tokenizer, doc, max_length=seq_len)
            f.write(" ".join(str(i) for i in ids) + "\n")
    print(f"[prepare_data] tokenized {len(cleaned_docs)} docs -> {tokenized_path}")

    # Train/val split (content-hash based, deterministic).
    train_docs, val_docs = train_val_split(cleaned_docs, val_fraction=val_split, seed=shuffle_seed)
    print(f"[prepare_data] split: train={len(train_docs)} val={len(val_docs)}")

    write_shards(train_docs, splits_dir, f"stage{stage}_train")
    write_shards(val_docs, splits_dir, f"stage{stage}_val")

    # Quality reports.
    train_report = quality_report(train_docs, f"stage{stage}_train")
    val_report = quality_report(val_docs, f"stage{stage}_val")
    save_quality_report(train_report, splits_dir, stage)
    save_quality_report(val_report, splits_dir, stage)

    # Persist a manifest tying config + stage to outputs.
    manifest = {
        "stage": stage,
        "seq_len": seq_len,
        "val_split": val_split,
        "seed": shuffle_seed,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "tokenizer_vocab": config.get("data", {}).get("tokenizer_vocab"),
        "files": {
            "cleaned": str(tokenized_path),
            "train": str(splits_dir / f"stage{stage}_train.txt"),
            "val": str(splits_dir / f"stage{stage}_val.txt"),
        },
    }
    manifest_path = splits_dir / f"stage{stage}_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[prepare_data] manifest -> {manifest_path}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_prepare(
    stage: int = 1,
    data_dir: str = "data/raw",
    out_dir: str = "data/processed",
    config_path: str = "configs/base.yaml",
    dry_run: bool = False,
    sample: int = 0,
) -> None:
    """Run the full (or dry-run) preparation pipeline for a stage."""
    config = _load_config(config_path)
    print(f"[prepare_data] stage={stage} config={config_path} dry_run={dry_run}")

    if dry_run:
        n = sample or 1000
        print(f"[prepare_data] dry-run: would process ~{n} docs per source")
        sources = get_stage_sources(stage)
        for s in sources:
            print(f"  - {s.name}: {s.url} license={s.license} cap={s.max_items}")
        print(f"[prepare_data] estimated stage total cap: {total_items_for_stage(stage)} docs")
        print("[prepare_data] dry-run complete (no downloads).")
        return

    # Step 1: download.
    download_stage(stage, data_dir, max_items_per_source=sample or None)

    # Step 2: clean + dedup.
    cleaned_docs, _cfg = prepare_cleaned(stage, data_dir, out_dir, config)

    # Step 3: tokenizer.
    tokenizer = train_and_save_tokenizer(cleaned_docs, data_dir, out_dir, config, stage)

    # Step 4 & 5: tokenize + split + quality.
    tokenize_and_split(cleaned_docs, tokenizer, stage, data_dir, out_dir, config)

    print("[prepare_data] pipeline complete.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare dataset shards (Phase 2)")
    parser.add_argument("--stage", type=int, default=1, help="training stage (1-5)")
    parser.add_argument("--data-dir", default="data/raw", help="raw data directory")
    parser.add_argument("--out-dir", default="data/processed", help="processed output directory")
    parser.add_argument("--config", default="configs/base.yaml", help="config YAML path")
    parser.add_argument("--dry-run", action="store_true", help="validate logic, no downloads")
    parser.add_argument("--sample", type=int, default=0, help="max docs per source (dry-run size)")
    args = parser.parse_args(argv)

    run_prepare(
        stage=args.stage,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        config_path=args.config,
        dry_run=args.dry_run,
        sample=args.sample,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())