"""Mamba-2 in plain PyTorch, for the encoder and decoder of H-Net.

A selective state space model keeps a state h_t per head (a d_head x d_state matrix) and
updates it at every position:

    h_t = exp(dt_t * A) * h_{t-1} + dt_t * x_t B_t^T,        y_t = h_t C_t + D * x_t

A is a negative scalar per head, so exp(dt_t * A) in (0, 1) is how much of the state
survives one step. dt_t, B_t and C_t are computed from the input: the model chooses, token
by token, how fast to forget (dt) and what to write (B) and read (C). This is Mamba-2's
"scalar times identity" A (Dao & Gu 2024), which makes the recurrence equal to a masked
matrix multiplication, a form of linear attention with a decay mask:

    y_t = sum_{s <= t} exp(sum_{r=s+1..t} dt_r A) (C_t . B_s) dt_s x_s

`ssd` evaluates it in chunks (the "SSD" algorithm): exact quadratic attention inside each
chunk of `chunk` positions, and the recurrence only between chunks, carried by one state
per chunk. Everything is matrix multiplication, so it runs on tensor cores without a
custom kernel. `ssd_reference` is the step-by-step recurrence the tests compare against.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def segsum(a: torch.Tensor) -> torch.Tensor:
    """(..., T) -> (..., T, T) with out[i, j] = a[j+1] + ... + a[i] for j <= i, -inf above.

    Built from a masked cumulative sum rather than a difference of cumulative sums, which
    loses precision when the sums are large.
    """
    T = a.size(-1)
    a = a.unsqueeze(-1).expand(*a.shape, T)  # (..., T, T): a[..., i, j] = a_i
    strict = torch.tril(torch.ones(T, T, dtype=torch.bool, device=a.device), diagonal=-1)
    out = torch.cumsum(a.masked_fill(~strict, 0), dim=-2)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=a.device))
    return out.masked_fill(~keep, -torch.inf)


def ssd(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk: int = 64
) -> torch.Tensor:
    """Chunked scan. x: (B, T, H, P) already scaled by dt; a: (B, T, H) = dt * A (<= 0);
    b, c: (B, T, H, N). Returns y: (B, T, H, P), without the D skip term. Runs in float32."""
    Bsz, T, H, P = x.shape
    pad = (-T) % chunk
    if pad:  # zero input and zero decay on padding: it changes nothing before it
        x, b, c = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (x, b, c))
        a = F.pad(a, (0, 0, 0, pad))
    x, a, b, c = x.float(), a.float(), b.float(), c.float()
    n = x.size(1) // chunk
    x = x.view(Bsz, n, chunk, H, P)
    b = b.view(Bsz, n, chunk, H, -1)
    c = c.view(Bsz, n, chunk, H, -1)
    a = a.view(Bsz, n, chunk, H).permute(0, 3, 1, 2)  # (B, H, n, l)
    a_cum = torch.cumsum(a, dim=-1)

    # 1. within each chunk: masked attention with decay weights
    decay = torch.exp(segsum(a))  # (B, H, n, l, s)
    scores = torch.einsum("bclhn,bcshn->bhcls", c, b) * decay
    y = torch.einsum("bhcls,bcshp->bclhp", scores, x)

    # 2. the state each chunk leaves behind, starting from zero
    to_end = torch.exp(a_cum[..., -1:] - a_cum)  # (B, H, n, l)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", b, to_end, x)

    # 3. pass states between chunks: state entering chunk k = decayed sum of earlier ones
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)  # (B, n+1, H, P, N)
    chunk_decay = torch.exp(segsum(F.pad(a_cum[..., -1], (1, 0))))  # (B, H, n+1, n+1)
    states = torch.einsum("bhzc,bchpn->bzhpn", chunk_decay, states)[:, :-1]

    # 4. what each position reads from the state that entered its chunk
    y = y + torch.einsum("bclhn,bchpn,bhcl->bclhp", c, states, torch.exp(a_cum))
    return y.reshape(Bsz, n * chunk, H, P)[:, :T]


def ssd_reference(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """The same recurrence, one position at a time (slow; for tests)."""
    Bsz, T, H, P = x.shape
    h = x.new_zeros(Bsz, H, P, b.size(-1))
    ys = []
    for t in range(T):
        h = torch.exp(a[:, t])[..., None, None] * h + x[:, t, :, :, None] * b[:, t, :, None, :]
        ys.append(torch.einsum("bhpn,bhn->bhp", h, c[:, t]))
    return torch.stack(ys, dim=1)


class Mamba2(nn.Module):
    """One Mamba-2 mixer (Dao & Gu 2024), as in mamba_ssm's Mamba2 with one group.

    in_proj -> [z | x B C | dt]; a causal depthwise convolution over (x, B, C) gives each
    position a short local window before the scan; after the scan, a gated RMSNorm
    norm(y * silu(z)) and out_proj. There is no MLP: in H-Net's encoder and decoder each
    layer is a mixer alone.
    """

    def __init__(
        self,
        n_embd: int,
        d_state: int = 64,
        expand: int = 2,
        head_dim: int = 64,
        d_conv: int = 4,
        chunk: int = 64,
        dt_min: float = 1e-3,
        dt_max: float = 0.1,
    ):
        super().__init__()
        d_inner = expand * n_embd
        assert d_inner % head_dim == 0, "expand * n_embd must be a multiple of head_dim"
        self.d_inner, self.d_state, self.head_dim, self.chunk = d_inner, d_state, head_dim, chunk
        self.n_heads = d_inner // head_dim
        conv_dim = d_inner + 2 * d_state
        self.in_proj = nn.Linear(n_embd, 2 * d_inner + 2 * d_state + self.n_heads, bias=False)
        self.conv = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1)
        # dt starts log-uniform in [dt_min, dt_max]: some heads remember for ~10 steps,
        # others for ~1000. Stored through the inverse of softplus.
        dt = torch.exp(
            torch.rand(self.n_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.n_heads))
        for p in (self.dt_bias, self.A_log, self.D):
            p._no_decay = True
        self.norm = nn.RMSNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, n_embd, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T, _ = u.shape
        z, xbc, dt = self.in_proj(u).split(
            [self.d_inner, self.d_inner + 2 * self.d_state, self.n_heads], dim=-1
        )
        xbc = F.silu(self.conv(xbc.transpose(1, 2))[..., :T].transpose(1, 2))
        x, b, c = xbc.split([self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias)  # (B, T, H)
        A = -torch.exp(self.A_log.float())
        x = x.view(B, T, self.n_heads, self.head_dim)
        # one group: every head shares B and C
        b = b.unsqueeze(2).expand(B, T, self.n_heads, self.d_state)
        c = c.unsqueeze(2).expand(B, T, self.n_heads, self.d_state)
        y = ssd(x * dt.unsqueeze(-1), dt * A, b, c, self.chunk)
        y = (y + self.D.float()[:, None] * x.float()).to(u.dtype).reshape(B, T, self.d_inner)
        return self.out_proj(self.norm(y * F.silu(z)))
