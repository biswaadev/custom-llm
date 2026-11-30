"""Data preparation pipeline (stub for Phase 2).

Planned: download -> clean -> deduplicate -> train tokenizer -> split ->
quality checks. See PROJECT_DESIGN.md §4. This CLI stub exists so the CI
dataset-dry-run job has something to invoke.
"""

from __future__ import annotations

import argparse
import sys


def run_prepare(stage: int = 1, data_dir: str = "data/raw", out_dir: str = "data/processed") -> None:
    print(f"[prepare_data] stage={stage} data_dir={data_dir} out_dir={out_dir}")
    print("[prepare_data] STUB: full pipeline implemented in Phase 2.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare dataset shards (stub)")
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--dry-run", action="store_true", help="validate logic without downloading")
    parser.add_argument("--sample", type=int, default=0, help="sample size for dry-run")
    args = parser.parse_args(argv)

    if args.dry_run:
        print(f"[prepare_data] dry-run sample={args.sample} (no download)")
    run_prepare(stage=args.stage, data_dir=args.data_dir, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())