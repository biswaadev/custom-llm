"""Data cleaning, filtering, and deduplication (Phase 2).

Pipeline per document:
  1. Whitespace / control-character normalization
  2. PII-ish pattern stripping (emails, phone numbers)
  3. Length filter (min chars, max chars)
  4. Repetition filter (no > 30% repeated n-grams)
  5. Language-ID filter (English only)
  6. Near-duplicate removal via MinHash LSH (13-grams, Jaccard >= 0.85)

All filters are deterministic and seeded for reproducibility.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

try:
    import langdetect  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - langdetect is optional at import time
    langdetect = None  # type: ignore[assignment]

try:
    import datasketch  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - datasketch is optional at import time
    datasketch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CleaningConfig:
    min_chars: int = 10
    max_chars_per_doc: int = 20_000
    dedup_ngram: int = 13
    dedup_jaccard_threshold: float = 0.85
    language: str = "en"
    repetition_max_ratio: float = 0.30  # max fraction of repeated n-grams


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b")
_WS_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace (incl. tabs/newlines) to single spaces."""
    return _WS_RE.sub(" ", text).strip()


def strip_pii(text: str) -> str:
    """Replace email addresses and phone numbers with placeholders."""
    text = _EMAIL_RE.sub(" [EMAIL] ", text)
    text = _PHONE_RE.sub(" [PHONE] ", text)
    return text


def remove_control_chars(text: str) -> str:
    """Remove control characters except newline/tab."""
    return "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)


def clean_text(text: str) -> str:
    """Full per-document cleaning: control chars, PII, whitespace."""
    text = remove_control_chars(text)
    text = strip_pii(text)
    text = normalize_whitespace(text)
    return text


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def passes_length_filter(text: str, cfg: CleaningConfig) -> bool:
    """Keep docs within [min_chars, max_chars_per_doc]."""
    return cfg.min_chars <= len(text) <= cfg.max_chars_per_doc


def passes_repetition_filter(text: str, cfg: CleaningConfig) -> bool:
    """Reject docs where > repetition_max_ratio of n-grams are exact duplicates."""
    n = cfg.dedup_ngram
    if len(text) < n:
        return True  # too short to have n-grams; keep
    ngrams = [text[i : i + n] for i in range(len(text) - n + 1)]
    if not ngrams:
        return True
    unique = len(set(ngrams))
    dup_ratio = 1.0 - (unique / len(ngrams))
    return dup_ratio <= cfg.repetition_max_ratio


def passes_language_filter(text: str, cfg: CleaningConfig) -> bool:
    """Keep English-only documents. Returns True if langdetect unavailable."""
    if langdetect is None:
        return True
    if len(text) < 20:
        return True  # too short for reliable detection; keep
    try:
        return langdetect.detect(text) == cfg.language
    except Exception:  # noqa: BLE001
        return True  # undetectable; keep rather than drop good data


# ---------------------------------------------------------------------------
# Deduplication (MinHash LSH)
# ---------------------------------------------------------------------------

def _ngrams(text: str, n: int) -> list[str]:
    return [text[i : i + n] for i in range(len(text) - n + 1)] if len(text) >= n else []


def deduplicate(
    docs: Iterable[str],
    cfg: CleaningConfig,
) -> list[str]:
    """Remove near-duplicate documents via MinHash LSH.

    Documents are compared on `dedup_ngram`-grams; pairs with Jaccard
    similarity >= `dedup_jaccard_threshold` are considered duplicates and
    only the first occurrence is kept.

    Returns the deduplicated list preserving original order.
    """
    if datasketch is None:
        # datasketch unavailable: return docs as-is (no dedup).
        return list(docs)

    docs = list(docs)
    n = cfg.dedup_ngram
    threshold = cfg.dedup_jaccard_threshold

    # num_perm trades accuracy for speed; 128 is a reasonable default.
    num_perm = 128
    lsh = datasketch.MinHashLSH(threshold=threshold, num_perm=num_perm)

    kept: list[str] = []
    for idx, doc in enumerate(docs):
        m = datasketch.MinHash(num_perm=num_perm)
        for gram in _ngrams(doc, n):
            m.update(gram.encode("utf-8"))
        # Query LSH for existing near-duplicates before inserting.
        duplicates = lsh.query(m)
        if not duplicates:
            lsh.insert(idx, m)
            kept.append(doc)
    return kept


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def clean_document(text: str, cfg: CleaningConfig) -> str | None:
    """Clean + filter a single document. Returns None if it should be dropped."""

    text = clean_text(text)
    if not passes_length_filter(text, cfg):
        return None
    if not passes_repetition_filter(text, cfg):
        return None
    if not passes_language_filter(text, cfg):
        return None
    return text


def clean_documents(
    docs: Iterable[str],
    cfg: CleaningConfig,
    dedup: bool = True,
) -> list[str]:
    """Clean, filter, and optionally deduplicate a stream of documents.

    Returns the final list of clean, unique documents in original order.
    """
    cleaned: list[str] = []
    for doc in docs:
        cleaned_doc = clean_document(doc, cfg)
        if cleaned_doc is not None:
            cleaned.append(cleaned_doc)

    if dedup:
        cleaned = deduplicate(cleaned, cfg)
    return cleaned