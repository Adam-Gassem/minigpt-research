"""Language models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLM(nn.Module):
    """Predicts the next token from the current token only.

    The whole model is one V x V table: row i holds the logits of the next token
    given token i. There is no context, so it can only learn character pair statistics.
    """

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.next_token_logits = nn.Embedding(vocab_size, vocab_size)
        # Small init gives near-uniform predictions, so the initial loss is about ln(V).
        # The default N(0, 1) init would start at about ln(V) + 0.5.
        nn.init.normal_(self.next_token_logits.weight, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.next_token_logits(idx)  # (B, T) -> (B, T, V)
        loss = None
        if targets is not None:
            # cross_entropy expects (N, V) logits and (N,) targets: flatten batch and time.
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss


@torch.no_grad()
def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    block_size: int | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    """Autoregressively sample `max_new_tokens` tokens after the prompt `idx` of shape (B, T)."""
    for _ in range(max_new_tokens):
        context = idx if block_size is None else idx[:, -block_size:]
        logits, _ = model(context)
        logits = logits[:, -1, :] / temperature  # only the last position predicts the next token
        if top_k is not None:
            kth_largest = torch.topk(logits, top_k).values[:, -1, None]
            logits = logits.masked_fill(logits < kth_largest, float("-inf"))
        next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx
