"""PyTorch DataLoader for language modeling (Phase 2).

Loads tokenized text shards, packs them into fixed-length blocks of
`seq_len` tokens with a causal next-token target (shifted by one).
Supports streaming over many shards without loading everything into RAM.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset


class CausalLMBlockDataset(IterableDataset):
    """Yields (input_ids, targets) blocks of length seq_len.

    Each block is a contiguous window of tokens; targets are input shifted
    by one position (next-token prediction). Blocks are drawn from a pool
    of shard files and reshuffled each epoch via a seeded RNG.
    """

    def __init__(
        self,
        shard_paths: list[str | Path],
        tokenizer,
        seq_len: int = 2048,
        seed: int = 42,
        buffer_size: int = 1_000_000,  # token buffer for packing blocks
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ):
        self.shard_paths = [str(p) for p in shard_paths]
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.seed = seed
        self.buffer_size = buffer_size
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    def _iter_tokens(self) -> Iterator[int]:
        """Stream token ids from all shards, inserting BOS/EOS between docs."""
        for shard in self.shard_paths:
            with open(shard, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ids = self.tokenizer.encode(line).ids
                    if self.bos_token_id is not None:
                        ids = [self.bos_token_id] + ids
                    if self.eos_token_id is not None:
                        ids = ids + [self.eos_token_id]
                    yield from ids

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        # Shard order differs per worker for data-parallel training.
        start = 0
        step = 1
        if worker_info is not None:
            start = worker_info.id
            step = worker_info.num_workers

        # Deterministic reshuffle per epoch using worker-specific seed.
        import random

        rng = random.Random(self.seed + (start * 1000003))
        ordered_shards = sorted(self.shard_paths)
        my_shards = ordered_shards[start::step]
        rng.shuffle(my_shards)

        buffer: list[int] = []
        for shard in my_shards:
            with open(shard, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ids = self.tokenizer.encode(line).ids
                    if self.bos_token_id is not None:
                        ids = [self.bos_token_id] + ids
                    if self.eos_token_id is not None:
                        ids = ids + [self.eos_token_id]
                    buffer.extend(ids)
                    # Emit as many full blocks as possible from the buffer.
                    while len(buffer) >= self.seq_len + 1:
                        block = buffer[: self.seq_len + 1]
                        buffer = buffer[self.seq_len :]  # overlap by seq_len for context
                        x = torch.tensor(block[:-1], dtype=torch.long)
                        y = torch.tensor(block[1:], dtype=torch.long)
                        yield x, y


def build_dataloader(
    shard_paths: list[str | Path],
    tokenizer,
    seq_len: int = 2048,
    batch_size: int = 1,
    num_workers: int = 0,
    seed: int = 42,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
) -> DataLoader:
    """Build a DataLoader over causal LM blocks."""
    dataset = CausalLMBlockDataset(
        shard_paths=shard_paths,
        tokenizer=tokenizer,
        seq_len=seq_len,
        seed=seed,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        # IterableDataset: batch_size is applied by the DataLoader collator.
    )