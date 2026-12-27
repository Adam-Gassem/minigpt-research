"""H-Net (Hwang, Wang & Gu 2025): a byte-level language model that learns its own chunking.

One stage, as in the paper's 1-stage model:

    bytes -> embedding -> encoder (Mamba-2) -> routing: where do chunks start?
          -> keep one vector per chunk -> main network (transformer) over chunks
          -> smoothing + upsampling back to bytes, + a residual from the encoder
          -> decoder (Mamba-2) -> next-byte logits

Routing (paper eq. 4). The router compares each position with the one before it:
p_t = (1 - cos(W_q x_t, W_k x_{t-1})) / 2, a boundary where p_t >= 0.5, and the first
position always starts a chunk. A chunk starts where the encoder's representation changes
direction, which for text turns out to be mostly at spaces.

Dechunking (eqs. 5-9). The main network's chunk outputs are smoothed by an exponential
moving average whose rate is the boundary probability, z_k = P_k z_k + (1 - P_k) z_{k-1},
so an uncertain boundary blends into the previous chunk instead of switching abruptly.
Each byte then takes the vector of the chunk it belongs to, multiplied by its confidence
c_t (p_t at boundaries, 1 - p_t elsewhere) through a straight-through estimator: the
forward value is 1, but the gradient reaches the router. These two are how the discrete
choice of boundaries gets a training signal.

A ratio loss (eq. 10) pulls the fraction of boundaries F and the mean probability G toward
1/N, so the main network sees about one vector per N bytes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.mamba import Mamba2, ssd
from minigpt.model import Block, Rotary


@dataclass
class HNetConfig:
    block_size: int = 4544  # bytes per sequence: the BPE baseline's 1024 tokens x 4.44
    vocab_size: int = 256
    d_outer: int = 256  # encoder / decoder width
    n_encoder: int = 4  # Mamba-2 layers (the paper always uses 4)
    n_decoder: int = 4
    d_state: int = 64
    d_main: int = 512  # main network: the baseline's transformer blocks on chunks
    n_main: int = 8
    n_head: int = 8
    target_ratio: float = 6.0  # N: target bytes per chunk (the paper's 1-stage setting)
    ratio_coef: float = 0.03  # alpha
    chunking: str = "learned"  # "learned" (the router) or "space": a chunk starts at every word


class MambaStack(nn.Module):
    """Pre-norm residual Mamba-2 layers (no MLP), then a final RMSNorm (the paper's
    "norm balance": every network ends in a norm, so the main network's deeper, larger
    features do not drown the encoder's residual)."""

    def __init__(self, d: int, n: int, d_state: int) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.RMSNorm(d) for _ in range(n))
        self.mixers = nn.ModuleList(Mamba2(d, d_state=d_state) for _ in range(n))
        self.norm_f = nn.RMSNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for norm, mixer in zip(self.norms, self.mixers, strict=True):
            x = x + mixer(norm(x))
        return self.norm_f(x)


class MainNetwork(nn.Module):
    """The modern baseline's blocks (RoPE, RMSNorm, SwiGLU) over the chunk sequence."""

    def __init__(self, d: int, n: int, n_head: int, max_len: int) -> None:
        super().__init__()
        rotary = Rotary(d // n_head, max_len)
        self.blocks = nn.ModuleList(
            Block(d, n_head, norm="rmsnorm", mlp="swiglu", bias=False, rotary=rotary, layer_id=i)
            for i in range(n)
        )
        self.norm_f = nn.RMSNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.norm_f(x)


def route(x: torch.Tensor, w_q: nn.Linear, w_k: nn.Linear) -> tuple[torch.Tensor, torch.Tensor]:
    """Boundary probabilities p (B, T) and boundaries b (B, T), with p_0 = 1."""
    q = F.normalize(w_q(x[:, 1:]).float(), dim=-1)
    k = F.normalize(w_k(x[:, :-1]).float(), dim=-1)
    p = ((1 - (q * k).sum(-1)) / 2).clamp(0, 1)
    p = F.pad(p, (1, 0), value=1.0)
    return p, p >= 0.5


def space_boundaries(idx: torch.Tensor) -> torch.Tensor:
    """A fixed segmentation for comparison (as in SpaceByte): a chunk starts at the first
    letter or digit after a byte that is neither (space, punctuation, newline). UTF-8
    continuation bytes count as letters, so a character is never split."""
    between = lambda lo, hi: (idx >= lo) & (idx <= hi)  # noqa: E731
    word = between(48, 57) | between(65, 90) | between(97, 122) | (idx >= 128)
    b = word[:, 1:] & ~word[:, :-1]
    return F.pad(b, (1, 0), value=True)


def chunk(x: torch.Tensor, p: torch.Tensor, b: torch.Tensor, multiple: int = 64, cap: int = 0):
    """Keep the vectors at boundaries, left-aligned and padded to a common length.

    Returns chunks (B, M, D), their boundary probabilities (B, M) and a validity mask; M is
    the largest chunk count in the batch rounded up to `multiple` (few distinct shapes, so
    torch.compile recompiles rarely). Padding sits after the last real chunk, so with causal
    layers it never affects a real one. `cap` bounds M against memory blow-ups when early
    in training a batch puts a boundary at nearly every byte; chunks beyond it are dropped
    (their bytes reuse the last kept chunk, see dechunk). It never binds near the target.
    """
    B, T, _ = x.shape
    counts = b.sum(1)
    M = min(T, cap or T, -(-int(counts.max()) // multiple) * multiple)
    pos = torch.arange(T, device=x.device)
    order = torch.where(b, pos, T + pos).argsort(dim=1)[:, :M]  # boundary positions first
    valid = torch.arange(M, device=x.device) < counts[:, None]
    chunks = x.gather(1, order[..., None].expand(B, M, x.size(-1))) * valid[..., None]
    probs = torch.where(valid, p.gather(1, order), torch.ones_like(p[:, :M]))
    return chunks, probs, valid


def smooth(z: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """EMA over chunks, z_k <- P_k z_k + (1 - P_k) z_{k-1}: a linear recurrence, computed
    with the same chunked scan as Mamba-2 (one head, state size 1)."""
    B, M, D = z.shape
    decay = torch.log((1 - probs).clamp(min=1e-6))  # log(1 - P); P_0 = 1 resets the state
    x = (probs[..., None] * z.float()).view(B, M, 1, D)
    ones = torch.ones(B, M, 1, 1, device=z.device)
    return ssd(x, decay[..., None], ones, ones, chunk=64).view(B, M, D)


def dechunk(z: torch.Tensor, p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Give each byte its chunk's (smoothed) vector, times STE(confidence)."""
    idx = b.long().cumsum(1) - 1  # chunk index of every byte; b[:, 0] is always True
    idx = idx.clamp(max=z.size(1) - 1)  # only binds if chunk() hit its cap
    out = z.gather(1, idx[..., None].expand(*idx.shape, z.size(-1)))
    conf = torch.where(b, p, 1 - p)
    ste = conf + (1 - conf).detach()  # forward value 1, gradient of conf
    return out * ste[..., None].to(out.dtype)


def ratio_loss(p: torch.Tensor, b: torch.Tensor, N: float) -> torch.Tensor:
    """N/(N-1) * ((N-1) F G + (1-F)(1-G)); equals 1 when F = G = 1/N."""
    f, g = b.float().mean(), p.mean()
    return N / (N - 1) * ((N - 1) * f * g + (1 - f) * (1 - g))


class HNet(nn.Module):
    def __init__(self, config: HNetConfig) -> None:
        super().__init__()
        c = self.config = config
        if c.d_main < c.d_outer:
            raise ValueError("d_main must be at least d_outer")
        self.embed = nn.Embedding(c.vocab_size, c.d_outer)
        self.encoder = MambaStack(c.d_outer, c.n_encoder, c.d_state)
        self.w_q = nn.Linear(c.d_outer, c.d_outer, bias=False)
        self.w_k = nn.Linear(c.d_outer, c.d_outer, bias=False)
        # widening to the main network appends a learned vector (paper 2.1.2), narrowing
        # back keeps the first d_outer dimensions; neither needs a projection
        self.pad = nn.Parameter(torch.zeros(c.d_main - c.d_outer))
        self.main = MainNetwork(c.d_main, c.n_main, c.n_head, c.block_size)
        self.residual = nn.Linear(c.d_outer, c.d_outer, bias=False)
        self.decoder = MambaStack(c.d_outer, c.n_decoder, c.d_state)
        self.head = nn.Linear(c.d_outer, c.vocab_size, bias=False)
        self.stats: dict[str, float] = {}
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        # residual-branch outputs scaled down with depth, as in the GPT
        for stack in (self.encoder, self.decoder):
            for mixer in stack.mixers:
                nn.init.normal_(mixer.out_proj.weight, std=0.02 / math.sqrt(2 * len(stack.mixers)))
        for name, p in self.main.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * self.config.n_main))
        # the router starts by comparing raw encoder states (as in the official code)
        nn.init.eye_(self.w_q.weight)
        nn.init.eye_(self.w_k.weight)
        self.w_q.weight._no_decay = self.w_k.weight._no_decay = True
        # the encoder residual starts at zero (paper 2.3): the decoder first sees chunks
        nn.init.zeros_(self.residual.weight)

    def stage_params(self) -> dict[str, list[nn.Parameter]]:
        """Parameters by stage, for per-stage learning rates."""
        main = list(self.main.parameters())
        ids = {id(p) for p in main}
        return {"outer": [p for p in self.parameters() if id(p) not in ids], "main": main}

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.encoder(self.embed(idx))
        p, b = self._route(idx, x)
        chunks, probs, valid = chunk(x, p, b, cap=self.config.block_size // 2)
        h = torch.cat([chunks, self.pad.to(chunks.dtype).expand(*chunks.shape[:2], -1)], -1)
        z = smooth(self.main(h), probs)
        z = dechunk(z, p, b)[..., : self.config.d_outer].to(x.dtype) + self.residual(x)
        logits = self.head(self.decoder(z))
        self.stats = {"bytes_per_chunk": b.numel() / b.sum(), "boundary_prob": p.mean()}
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
        if self.training and self.config.chunking == "learned":
            loss = loss + self.config.ratio_coef * ratio_loss(p, b, self.config.target_ratio)
        return logits, loss

    def _route(self, idx: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.chunking == "space":
            b = space_boundaries(idx)
            return b.float(), b  # certain decisions: no smoothing, STE weight 1
        return route(x, self.w_q, self.w_k)

    @torch.no_grad()
    def boundaries(self, idx: torch.Tensor) -> torch.Tensor:
        """Where chunks start, for inspection."""
        return self._route(idx, self.encoder(self.embed(idx)))[1]


@torch.no_grad()
def hnet_diagnostics(model: HNet, window: torch.Tensor, n_bytes: int = 600) -> dict:
    """The learned chunking of the first `n_bytes` of a validation window, as text pieces."""
    was_training = model.training
    model.eval()
    idx = window[None, :n_bytes].to(next(model.parameters()).device)
    b = model.boundaries(idx)[0].cpu()
    model.train(was_training)
    data = bytes(idx[0].tolist())
    starts = b.nonzero().flatten().tolist() + [n_bytes]
    pieces = [
        data[s:e].decode("utf-8", errors="replace")
        for s, e in zip(starts[:-1], starts[1:], strict=True)
    ]
    return {"chunks": pieces}


BYTE_CLASSES = ("space", "word start", "word end", "inside a word", "punctuation, digit, other")


def boundary_classes(idx: torch.Tensor, b: torch.Tensor) -> dict[str, dict[str, float]]:
    """Where boundaries fall, by the kind of byte that starts the chunk.

    For each class: its share of boundaries, its share of all bytes, and the probability that
    a byte of that class starts a chunk. A word is a run of ASCII letters; the first byte of
    each sequence (always a boundary) is left out.
    """
    alpha = lambda t: ((t >= 65) & (t <= 90)) | ((t >= 97) & (t <= 122))  # noqa: E731
    prev, cur = idx[:, :-1], idx[:, 1:]
    nxt = torch.cat([idx[:, 2:], torch.zeros_like(idx[:, :1])], dim=1)
    bb = b[:, 1:]
    masks = {
        "space": cur == 32,
        "word start": alpha(cur) & ~alpha(prev),
        "word end": alpha(cur) & alpha(prev) & ~alpha(nxt),
        "inside a word": alpha(cur) & alpha(prev) & alpha(nxt),
    }
    masks["punctuation, digit, other"] = ~alpha(cur) & (cur != 32)
    n = bb.sum().item()
    return {
        k: {
            "boundary_share": (bb & m).sum().item() / n,
            "byte_share": m.float().mean().item(),
            "p_boundary": (bb & m).sum().item() / max(1, m.sum().item()),
        }
        for k, m in masks.items()
    }
