"""Dataset pipeline: sources, cleaning, deduplication, tokenization, splits, dataloaders.

Legally accessible, appropriately licensed datasets only. Start small, scale
gradually (see PROJECT_DESIGN.md §4).
"""

__all__ = ["cleaning", "dataloader", "sources", "splits", "tokenize"]