"""Custom BPE tokenizer training and helpers (Phase 2).

Trains a HuggingFace `tokenizers` BPE on a stratified sample of the
pretraining corpus, saves tokenizer.json, and provides encode/decode with
truncation and padding.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

# Special tokens reserved at the front of the vocabulary.
SPECIAL_TOKENS: list[str] = ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"]


def train_tokenizer(
    texts: Iterable[str],
    vocab_size: int,
    output_path: str | Path,
    special_tokens: list[str] | None = None,
) -> Tokenizer:
    """Train a BPE tokenizer on `texts` and save to `output_path`.

    Args:
        texts: iterable of raw text documents (stratified sample).
        vocab_size: target vocabulary size (incl. special tokens).
        output_path: where to write tokenizer.json.
        special_tokens: optional override of the special-token list.

    Returns the trained Tokenizer.
    """
    specials = special_tokens or SPECIAL_TOKENS

    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=specials,
        show_progress=True,
    )

    def batch_iterator(batch_size: int = 1000) -> Iterator[list[str]]:
        batch: list[str] = []
        for text in texts:
            batch.append(text)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)
    tokenizer.enable_padding(pad_token="<|pad|>", pad_id=specials.index("<|pad|>"))
    # Truncation is applied per-call in encode() rather than globally here.

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))

    return tokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a trained tokenizer from tokenizer.json."""
    from tokenizers import Tokenizer as _Tokenizer

    return _Tokenizer.from_file(str(path))


def encode(tokenizer: Tokenizer, text: str, max_length: int | None = None) -> list[int]:
    """Encode text to token ids (optionally truncated)."""
    if max_length is not None:
        tokenizer.enable_truncation(max_length=max_length)
    return tokenizer.encode(text).ids


def decode(tokenizer: Tokenizer, ids: list[int], skip_special_tokens: bool = True) -> str:
    """Decode token ids back to text."""
    return tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)