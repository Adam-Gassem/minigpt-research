"""Language models."""

from __future__ import annotations

import math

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


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Reference causal attention, written out step by step. Inputs are (B, H, T, d).

    Position t mixes the values of positions 0..t, weighted by softmax(q_t . k_s / sqrt(d)).
    The model uses PyTorch's fused kernel instead; the tests check that both agree.
    """
    T, d = q.shape[-2:]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)  # (B, H, T, T): row t scores every s
    future = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))  # s > t gets weight exp(-inf) = 0
    return scores.softmax(dim=-1) @ v  # (B, H, T, d)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Each head projects the input to queries, keys and values of size d = n_embd / n_head,
    attends over the past within its own subspace, and the heads' outputs are concatenated
    and projected back to n_embd.
    """

    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd={n_embd} must be divisible by n_head={n_head}")
        self.n_head = n_head
        self.dropout = dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd)  # q, k and v for all heads in one matmul
        self.proj = nn.Linear(n_embd, n_embd)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, H, T, d): each head becomes a batch dimension
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).reshape(B, T, C)  # concatenate the heads
        return self.resid_dropout(self.proj(y))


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
