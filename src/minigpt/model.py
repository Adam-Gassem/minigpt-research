"""Language models."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.hyper import HyperConnection
from minigpt.moe import MoE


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


class Rotary(nn.Module):
    """Rotary position embedding (RoPE, Su et al. 2021).

    Splits each head's d dimensions into d/2 pairs and rotates pair i of the vector at
    position t by the angle t * base^(-2i/d). A rotation preserves lengths, and the dot
    product of a query rotated by angle a with a key rotated by angle b depends only on
    b - a: attention scores see relative positions, and no position vector is added to
    the residual stream.
    """

    def __init__(self, head_dim: int, block_size: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError(f"RoPE needs an even head dimension, got {head_dim}")
        inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(block_size, dtype=torch.float32), inv_freq)  # (T, d/2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate x of shape (B, H, T, d)."""
        T = x.size(-2)
        cos, sin = self.cos[:T].to(x.dtype), self.sin[:T].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]  # the two coordinates of each pair
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Each head projects the input to queries, keys and values of size d = n_embd / n_head,
    attends over the past within its own subspace, and the heads' outputs are concatenated
    and projected back to n_embd. With `rotary`, queries and keys are rotated by position
    before the scores are computed.
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        dropout: float = 0.0,
        bias: bool = True,
        rotary: Rotary | None = None,
    ) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd={n_embd} must be divisible by n_head={n_head}")
        self.n_head = n_head
        self.dropout = dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)  # q, k, v for all heads at once
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)
        self.rotary = rotary

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, H, T, d): each head becomes a batch dimension
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if self.rotary is not None:
            q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).reshape(B, T, C)  # concatenate the heads
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network: expand to 4C, GELU, project back to C."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        self.fc = nn.Linear(n_embd, 4 * n_embd, bias=bias)
        self.proj = nn.Linear(4 * n_embd, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


def swiglu_hidden(n_embd: int, multiple: int = 64) -> int:
    """Hidden width that gives SwiGLU's three matrices the parameters of a 4C GELU MLP.

    3 * C * h = 2 * C * 4C gives h = 8C/3, rounded up to a multiple of 64 for fast matmuls.
    """
    return multiple * math.ceil(8 * n_embd / 3 / multiple)


class SwiGLU(nn.Module):
    """Gated feed-forward network (Shazeer 2020): proj(silu(x W_gate) * (x W_up)).

    One branch decides, per hidden unit, how much of the other branch passes through.
    """

    def __init__(
        self, n_embd: int, dropout: float = 0.0, bias: bool = True, hidden: int = 0
    ) -> None:
        super().__init__()
        self.hidden = hidden or swiglu_hidden(n_embd)
        self.fc = nn.Linear(n_embd, 2 * self.hidden, bias=bias)  # gate and up in one matmul
        self.proj = nn.Linear(self.hidden, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.fc(x).split(self.hidden, dim=-1)
        return self.dropout(self.proj(F.silu(gate) * up))


def make_norm(kind: str, n_embd: int, bias: bool = True) -> nn.Module:
    """LayerNorm centres and rescales each vector; RMSNorm only rescales (Zhang & Sennrich 2019)."""
    if kind == "layernorm":
        return nn.LayerNorm(n_embd, bias=bias)
    if kind == "rmsnorm":
        return nn.RMSNorm(n_embd)
    raise ValueError(f"unknown norm {kind!r}")


class Block(nn.Module):
    """Pre-LN transformer block: x + attn(LN(x)), then x + mlp(LN(x)).

    Attention mixes information across positions; the MLP processes each position on its
    own. The residual additions keep a direct path from the input to the output, so the
    gradient reaches early layers without passing through every sublayer.
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        dropout: float = 0.0,
        residual: bool = True,
        norm: str = "layernorm",
        mlp: str = "gelu",
        bias: bool = True,
        rotary: Rotary | None = None,
        hc: str = "none",
        hc_streams: int = 4,
        hc_dynamic: bool = True,
        layer_id: int = 0,
        mlp_hidden: int = 0,
        moe_experts: int = 8,
        moe_top_k: int = 2,
    ) -> None:
        super().__init__()
        self.residual = residual  # False only for the ablation without skip connections
        self.ln1 = make_norm(norm, n_embd, bias)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout, bias, rotary)
        self.ln2 = make_norm(norm, n_embd, bias)
        if mlp not in ("gelu", "swiglu", "moe"):
            raise ValueError(f"unknown mlp {mlp!r}")
        if mlp == "moe":  # experts of width h/k: the FLOPs of one dense SwiGLU of width h
            hidden = mlp_hidden or swiglu_hidden(n_embd) // moe_top_k
            self.mlp = MoE(n_embd, hidden, moe_experts, moe_top_k)
        elif mlp == "swiglu":
            self.mlp = SwiGLU(n_embd, dropout, bias, mlp_hidden)
        else:
            self.mlp = MLP(n_embd, dropout, bias)
        # hyper-connections replace the two residual additions; x is then (B, T, n, C)
        self.hc_attn = self.hc_mlp = None
        if hc != "none":
            self.hc_attn = HyperConnection(n_embd, hc_streams, 2 * layer_id, hc, hc_dynamic)
            self.hc_mlp = HyperConnection(n_embd, hc_streams, 2 * layer_id + 1, hc, hc_dynamic)

    def ffn(self, h: torch.Tensor, aux: list | None) -> torch.Tensor:
        return self.mlp(h, aux) if isinstance(self.mlp, MoE) else self.mlp(h)

    def forward(self, x: torch.Tensor, aux: list | None = None) -> torch.Tensor:
        """`aux` collects auxiliary losses (MoE load balancing) to add to the training loss."""
        if self.hc_attn is not None:
            x = self.hc_attn(x, lambda h: self.attn(self.ln1(h)))
            return self.hc_mlp(x, lambda h: self.ffn(self.ln2(h), aux))
        if not self.residual:
            return self.ffn(self.ln2(self.attn(self.ln1(x))), aux)
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x), aux)
        return x


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    residual: bool = True
    # modern-baseline switches; the defaults are GPT-2's choices
    pos: str = "learned"  # "learned" absolute embeddings or "rope"
    norm: str = "layernorm"  # or "rmsnorm"
    mlp: str = "gelu"  # or "swiglu", or "moe" (SwiGLU experts, see minigpt.moe)
    mlp_hidden: int = 0  # SwiGLU / expert hidden width; 0 = 8C/3 (dense) or 8C/3/k (experts)
    moe_experts: int = 8
    moe_top_k: int = 2
    bias: bool = True  # biases in linear layers and LayerNorm
    # residual stream: "none" (standard), "hc" (hyper-connections) or "mhc" (manifold-constrained)
    hc: str = "none"
    hc_streams: int = 4
    hc_dynamic: bool = True
    # looped transformer: the stack of n_layer blocks is applied n_loop times, sharing weights
    n_loop: int = 1


class GPT(nn.Module):
    """A GPT-2 style decoder: token + position embeddings, n_layer blocks, final norm, head.

    GPTConfig's pos / norm / mlp / bias switch each GPT-2 component for its modern
    replacement, one at a time, for the baseline ablations.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        if config.n_loop < 1:
            raise ValueError(f"n_loop must be >= 1, got {config.n_loop}")
        if config.hc not in ("none", "hc", "mhc"):
            raise ValueError(f"unknown hc {config.hc!r}")
        if config.pos not in ("learned", "rope"):
            raise ValueError(f"unknown pos {config.pos!r}")
        self.pos_emb = (
            nn.Embedding(config.block_size, config.n_embd) if config.pos == "learned" else None
        )
        # one Rotary module shared by every layer: it only holds fixed cos/sin tables
        rotary = (
            Rotary(config.n_embd // config.n_head, config.block_size)
            if config.pos == "rope"
            else None
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            Block(
                config.n_embd,
                config.n_head,
                config.dropout,
                config.residual,
                config.norm,
                config.mlp,
                config.bias,
                rotary,
                config.hc,
                config.hc_streams,
                config.hc_dynamic,
                layer_id=i,
                mlp_hidden=config.mlp_hidden,
                moe_experts=config.moe_experts,
                moe_top_k=config.moe_top_k,
            )
            for i in range(config.n_layer)
        )
        self.ln_f = make_norm(config.norm, config.n_embd, config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying (as in GPT-2): the output layer reuses the token embedding matrix.
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # Each block adds two outputs to the residual stream, so its variance grows with
        # depth. GPT-2 scales the init of those projections by 1/sqrt(2 * n_layer); a looped
        # model adds n_layer * n_loop times, so the effective depth is used.
        depth = config.n_layer * config.n_loop
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * depth))
        # expert down-projections get the same depth-scaled init as the dense ones
        for m in self.modules():
            if isinstance(m, MoE):
                nn.init.normal_(m.w_proj, std=0.02 / math.sqrt(2 * depth))
        # hyper-connections start as their static maps: the dynamic part is zero at init
        for m in self.modules():
            if isinstance(m, HyperConnection) and m.dynamic:
                nn.init.zeros_(m.phi.weight)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(f"sequence length {T} > block_size {self.config.block_size}")
        x = self.tok_emb(idx)  # (B, T, C)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.drop(x)
        if self.config.hc != "none":  # n copies of the embedding, one per stream
            x = x.unsqueeze(2).expand(B, T, self.config.hc_streams, x.size(-1)).contiguous()
        aux: list[torch.Tensor] = []
        for _ in range(self.config.n_loop):
            for block in self.blocks:
                x = block(x, aux)
        if self.config.hc != "none":  # streams are summed before the final norm
            x = x.sum(dim=2)
        logits = self.lm_head(self.ln_f(x))  # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
            if aux and self.training:  # only in training: validation losses stay pure
                loss = loss + sum(aux)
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
