"""Full decoder-only Transformer stack.

Token embeddings -> N Transformer blocks -> final norm -> LM head.

Causal mask is built once per sequence length and reused across blocks.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from .block import TransformerBlock
from .config import ModelConfig
from .embeddings import LMHead, TokenEmbedding
from .norms import build_norm


class GPTLikeTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.tok_emb = TokenEmbedding(config.vocab_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(layer_id=i, config=config) for i in range(config.n_layers)]
        )

        self.ln_f = build_norm(config.d_model, config.norm, config.norm_eps, bias=config.bias)

        # Output head: tied to token embedding if weight_tying.
        head_weight: nn.Parameter | None = (
            cast(nn.Parameter, self.tok_emb.embedding.weight)
            if config.weight_tying
            else None
        )
        self.lm_head = LMHead(
            d_model=config.d_model,
            vocab_size=config.vocab_size,
            bias=config.bias,
            weight=head_weight,
        )
        if config.weight_tying:
            # Mark as tied so LMHead.reset_parameters does not re-init it.
            self.lm_head.weight._tied = True  # type: ignore[attr-defined]

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        offset: int = 0,
    ):
        """Forward pass.

        token_ids: (batch, seq_len)
        targets:   (batch, seq_len) — if provided, returns causal cross-entropy loss.
        mask:      optional causal mask (batch, 1, seq_len, seq_len).
        offset:    starting position for RoPE (KV-cache support).

        Returns:
            logits: (batch, seq_len, vocab_size)
            loss:   scalar or None
        """
        _batch, seq_len = token_ids.shape

        # Build causal mask once if not supplied.
        if mask is None:
            causal = torch.tril(torch.ones(seq_len, seq_len, device=token_ids.device, dtype=torch.bool))
            mask = causal.view(1, 1, seq_len, seq_len)

        x = self.drop(self.tok_emb(token_ids))  # (batch, seq_len, d_model)

        for block in self.blocks:
            x = block(x, mask=mask, offset=offset)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)

        loss = None
        if targets is not None:
            # Shift: predict next token. logits[:, :-1] -> targets[:, 1:].
            logits_flat = logits[:, :-1].contiguous().view(-1, logits.size(-1))
            targets_flat = targets[:, 1:].contiguous().view(-1)
            loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
    ) -> torch.Tensor:
        """Greedy / sampled autoregressive generation.

        Appends tokens to token_ids up to max_new_tokens or until EOS.
        Simple loop (no KV cache) — fine for small models and short
        generations; a KV cache can be added later for speed.
        """
        self.eval()
        generated = token_ids.clone()

        for _ in range(max_new_tokens):
            # Crop to max_seq_len context window.
            input_ids = generated[:, -self.config.max_seq_len :]
            logits, _ = self.forward(input_ids, mask=None, offset=0)
            logits = logits[:, -1, :]  # (batch, vocab_size)

            if temperature != 1.0:
                logits = logits / temperature

            if top_k is not None:
                logits = self._top_k_filter(logits, top_k)
            if top_p is not None:
                logits = self._top_p_filter(logits, top_p)

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (batch, 1)
            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return generated

    @staticmethod
    def _top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
        top_k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, top_k, dim=-1)
        min_values = values[:, -1].unsqueeze(-1)
        return torch.where(logits < min_values, torch.full_like(logits, float("-inf")), logits)

    @staticmethod
    def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        # Remove tokens with cumulative probability above top_p (keep the first above threshold).
        sorted_indices_to_remove = cum_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits = logits.masked_fill(indices_to_remove, float("-inf"))
        return logits