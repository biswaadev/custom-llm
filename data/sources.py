"""Declared dataset sources with licenses and size caps.

See PROJECT_DESIGN.md §4 (Dataset Strategy). Every source here must be
legally accessible and appropriately licensed. Licenses are re-verified
at download time and logged; unclear licenses exclude the source.

Stage mapping:
  1 pretrain  -> English language understanding (vocab, grammar, context)
  2 reasoning -> logical, mathematical, common-sense reasoning
  3 instruction -> instruction following / conversation
  4 programming -> programming concepts & code explanations
  5 reading -> reading comprehension
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataSource:
    name: str
    url: str          # HuggingFace dataset id or direct URL
    license: str      # SPDX-like short identifier (verified at download)
    max_items: int    # size cap — start small, scale gradually
    text_field: str   # field name containing the text
    split: str = "train"  # dataset split to use
    config: str | None = None  # optional dataset config (for multi-config datasets)


# ---------------------------------------------------------------------------
# Stage 1: pretraining — English vocab, grammar, sentence structure, context
# ---------------------------------------------------------------------------
PRETRAIN_SOURCES: list[DataSource] = [
    DataSource(
        name="tiny-stories",
        url="roneneldan/TinyStories",
        license="MIT",
        max_items=200_000,
        text_field="text",
        split="train",
    ),
    # Wikipedia sample — clean encyclopedic English (CC-SA).
    DataSource(
        name="wikipedia-sample",
        url="wikipedia",
        license="CC-BY-SA-3.0",
        max_items=100_000,
        text_field="text",
        split="train",
    ),
    # Common Pile — large, openly licensed, diverse English text for linguistic
    # quality and reduced bias. Added per architecture optimization: source from
    # high-quality openly licensed repositories (Common Pile v0.1).
    DataSource(
        name="common-pile-wikimedia",
        url="common-pile/wikimedia",
        license="CC-BY-SA-3.0 / public domain",
        max_items=150_000,
        text_field="text",
        split="train",
    ),
]

# ---------------------------------------------------------------------------
# Stage 2: reasoning — logic, math, common sense, structured problem-solving
# ---------------------------------------------------------------------------
REASONING_SOURCES: list[DataSource] = [
    DataSource(
        name="gsm8k",
        url="gsm8k",
        license="MIT",
        max_items=75_000,
        text_field="question",
        split="train",
    ),
    DataSource(
        name="math",
        url="hendrycks/math",
        license="MIT",
        max_items=50_000,
        text_field="problem",
        split="train",
    ),
    DataSource(
        name="strategyqa",
        url="etaotin/strategyqa",
        license="CC-BY-4.0",
        max_items=30_000,
        text_field="question",
        split="train",
    ),
    # BIG-Bench Hard — 23 challenging reasoning tasks (logic, math, common sense).
    # Multi-config dataset; load one representative config at a time.
    DataSource(
        name="big-bench-hard",
        url="Joschka/big_bench_hard",
        license="MIT",
        max_items=10_000,
        text_field="question",
        split="boolean_expressions",
        config="boolean_expressions",
    ),
    # TheoremQA — STEM theorem-driven question answering (MIT).
    DataSource(
        name="theorem-qa",
        url="TIGER-Lab/TheoremQA",
        license="MIT",
        max_items=5_000,
        text_field="question",
        split="test",
        config="default",
    ),
    # AQuA-RAT — ~100k algebraic word problems with step-by-step rationales (Apache-2.0).
    DataSource(
        name="aqua-rat",
        url="deepmind/aqua_rat",
        license="Apache-2.0",
        max_items=40_000,
        text_field="question",
        split="train",
    ),
]

# ---------------------------------------------------------------------------
# Stage 3: instruction fine-tuning — follow instructions, maintain conversation
# ---------------------------------------------------------------------------
INSTRUCTION_SOURCES: list[DataSource] = [
    DataSource(
        name="oasst1",
        url="OpenAssistant/oasst1",
        license="Apache-2.0",
        max_items=100_000,
        text_field="text",
        split="train",
    ),
    DataSource(
        name="dolly-15k",
        url="databricks/databricks-dolly-15k",
        license="CC-BY-SA-3.0 / Databricks permissive",
        max_items=15_000,
        text_field="instruction",
        split="train",
    ),
]

# ---------------------------------------------------------------------------
# Stage 4: programming — code logic & concept explanations (not syntax memorization)
# ---------------------------------------------------------------------------
# Language-specific syntax is deliberately excluded from training data; syntax is
# taught through documentation at inference time. This stage covers general
# code-logic and problem-solving concepts rather than rote syntax.
PROGRAMMING_SOURCES: list[DataSource] = [
    # CodeContests — competitive programming problem statements in English
    # (CC BY 4.0). The `description` field is the natural-language problem
    # statement, which teaches problem decomposition and algorithmic logic
    # without requiring the model to memorize any language syntax.
    DataSource(
        name="code-contests",
        url="deepmind/code_contests",
        license="CC-BY-4.0",
        max_items=10_000,
        text_field="description",
        split="train",
    ),
    # LogicPro — program-guided logical reasoning on LeetCode-style algorithm
    # problems (Apache-2.0). Provides English reasoning chains that model how
    # to work through a coding problem step by step.
    DataSource(
        name="logicpro",
        url="jiangjin/LogicPro",
        license="Apache-2.0",
        max_items=20_000,
        text_field="content",
        split="train",
    ),
]

# ---------------------------------------------------------------------------
# Stage 5: reading comprehension — QA over provided passages
# ---------------------------------------------------------------------------
READING_SOURCES: list[DataSource] = [
    DataSource(
        name="squad",
        url="squad",
        license="CC-BY-SA-4.0",
        max_items=80_000,
        text_field="context",
        split="train",
    ),
]


STAGE_SOURCES: dict[int, list[DataSource]] = {
    1: PRETRAIN_SOURCES,
    2: REASONING_SOURCES,
    3: INSTRUCTION_SOURCES,
    4: PROGRAMMING_SOURCES,
    5: READING_SOURCES,
}


def get_stage_sources(stage: int) -> list[DataSource]:
    """Return the declared sources for a training stage."""
    if stage not in STAGE_SOURCES:
        raise ValueError(f"Unknown stage {stage}; valid stages: {sorted(STAGE_SOURCES)}")
    return STAGE_SOURCES[stage]


def total_items_for_stage(stage: int) -> int:
    """Sum of max_items across all sources in a stage (cap estimate)."""
    return sum(s.max_items for s in get_stage_sources(stage))