"""Training loop: mixed precision, gradient accumulation, clipping, cosine LR,
checkpointing, resume. CPU smoke test first, then Modal GPU runs.
"""

__all__ = ["checkpoint", "losses", "scheduler", "train", "trainer"]