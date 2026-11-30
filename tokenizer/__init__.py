"""Custom BPE tokenizer (trained with HuggingFace `tokenizers`).

Trains a 32,000-token BPE on a stratified sample of the pretraining corpus,
saves tokenizer.json, and provides encode/decode helpers with truncation
and padding.
"""

__all__ = ["train_tokenizer"]