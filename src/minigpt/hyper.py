"""Hyper-connections (HC, Zhu et al. 2024) and manifold-constrained HC (mHC, Xie et al. 2025).

A standard residual stream is one vector per token, x, updated by x <- x + F(x). HC widens
it to n parallel streams, an (n, C) matrix X per token, and lets the network learn how the
streams are read, written and mixed around every sublayer F:

    h      = H_pre X                    (1 x n) weights: which streams F reads
    X_new  = H_res X + H_post^T F(h)    (n x n) mixing of the streams, (1 x n) write weights

With n = 1, H_pre = H_post = H_res = 1 this is exactly the standard residual x + F(x).
"Dynamic" HC makes the three maps depend on the token: a small linear layer reads the
(normalised, flattened) streams and adds a correction to static, learned biases.

Unconstrained HC can learn any H_res. Across L sublayers the residual path multiplies
the signal by the product H_res^(L) ... H_res^(1), whose gain can grow or shrink
exponentially with depth. mHC projects every H_res onto the doubly stochastic matrices
(non-negative, rows and columns summing to 1) with Sinkhorn-Knopp iterations. A doubly
stochastic matrix maps the all-ones vector to itself and has spectral norm 1, and a
product of doubly stochastic matrices is doubly stochastic, so the residual path can
neither blow the signal up nor shrink it, at any depth. H_pre and H_post are kept
non-negative with sigmoids.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinkhorn(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """Project (..., n, n) logits onto doubly stochastic matrices (Sinkhorn & Knopp 1967).

    Exponentiating makes every entry positive; alternately dividing by row sums and column
    sums converges to the doubly stochastic matrix closest to it in KL divergence. Columns
    sum to 1 exactly after the last step, rows up to the remaining error, which grows when
    the logits are far apart and the iteration converges slowly.

    The iteration runs in the log domain (subtracting log-sum-exps instead of dividing by
    sums): in the plain form, a row whose logits spread by more than ~88 underflows to all
    zeros in float32 and the division gives NaN. Runs in float32 (or float64 if given).
    """
    z = logits if logits.dtype == torch.float64 else logits.float()
    for _ in range(iters):
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)
    return torch.exp(z)


def no_decay(p: nn.Parameter) -> nn.Parameter:
    """Mark a parameter to be left out of weight decay (see train.make_optimizer)."""
    p._no_decay = True
    return p


class HyperConnection(nn.Module):
    """Reads n residual streams into one sublayer input, and writes and mixes them after.

    kind="hc": H = static + alpha * tanh(dynamic), initialised so that the block reads
    stream (layer mod n), writes its output to every stream and leaves the streams unmixed
    (H_res = I), as in Zhu et al.
    kind="mhc": H_pre = sigmoid(.), H_post = 2 sigmoid(.), H_res = sinkhorn(.), initialised
    so that the block reads the mean of the streams (H_pre = 1/n), writes its output to every
    stream (H_post = 1) and starts close to the identity (H_res diagonal ~0.95 for n = 4).
    In both, the dynamic part is a zero-initialised linear map of the RMS-normalised,
    flattened streams, scaled by learnable alphas that start at 0.01.
    """

    OFF_DIAGONAL_LOGIT = -4.0  # mHC: Sinkhorn of 0 / -4 logits is ~0.95 on the diagonal

    def __init__(
        self, n_embd: int, n_streams: int, layer_id: int, kind: str = "mhc", dynamic: bool = True
    ) -> None:
        super().__init__()
        if kind not in ("hc", "mhc"):
            raise ValueError(f"unknown hyper-connection kind {kind!r}")
        if kind == "mhc" and n_streams < 2:
            raise ValueError("mhc needs at least 2 streams")
        n = n_streams
        self.n, self.kind, self.dynamic = n, kind, dynamic
        if kind == "hc":
            pre = torch.zeros(n)
            pre[layer_id % n] = 1.0
            post, res = torch.ones(n), torch.eye(n)
        else:
            pre = torch.full((n,), -math.log(n - 1))  # sigmoid(-log(n-1)) = 1/n
            post = torch.zeros(n)  # 2 * sigmoid(0) = 1
            res = torch.full((n, n), self.OFF_DIAGONAL_LOGIT).fill_diagonal_(0.0)
        self.b_pre = no_decay(nn.Parameter(pre))
        self.b_post = no_decay(nn.Parameter(post))
        self.b_res = no_decay(nn.Parameter(res))
        if dynamic:
            self.norm = nn.RMSNorm(n * n_embd)
            self.phi = nn.Linear(n * n_embd, 2 * n + n * n, bias=False)
            nn.init.zeros_(self.phi.weight)
            self.alpha = no_decay(nn.Parameter(torch.full((3,), 0.01)))
        self.record = False  # set by hc_diagnostics, on the uncompiled model only
        self.last_res: torch.Tensor | None = None

    def maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """H_pre (B, T, n), H_post (B, T, n) and H_res (B, T, n, n) for streams x (B, T, n, C)."""
        B, T, n, _ = x.shape
        if self.dynamic:
            d = self.phi(self.norm(x.flatten(-2))).float()
            d_pre, d_post, d_res = d.split([n, n, n * n], dim=-1)
            d_res = d_res.view(B, T, n, n)
            a = self.alpha
        else:
            d_pre = d_post = x.new_zeros(B, T, n, dtype=torch.float32)
            d_res = x.new_zeros(B, T, n, n, dtype=torch.float32)
            a = torch.zeros(3, device=x.device)
        if self.kind == "hc":
            pre = self.b_pre + a[0] * torch.tanh(d_pre)
            post = self.b_post + a[1] * torch.tanh(d_post)
            res = self.b_res + a[2] * torch.tanh(d_res)
        else:
            pre = torch.sigmoid(self.b_pre + a[0] * d_pre)
            post = 2 * torch.sigmoid(self.b_post + a[1] * d_post)
            res = sinkhorn(self.b_res + a[2] * d_res)
        return pre, post, res

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        pre, post, res = self.maps(x)
        if self.record:
            self.last_res = res.detach()
        dt = x.dtype
        # broadcast-and-sum rather than einsum: with n = 4 these are memory-bound
        # elementwise ops, which compile into fused kernels instead of tiny batched matmuls
        h = (pre.to(dt).unsqueeze(-1) * x).sum(dim=-2)  # (B, T, C)
        y = sublayer(h)
        mixed = (res.to(dt).unsqueeze(-1) * x.unsqueeze(-3)).sum(dim=-2)  # (B, T, n, C)
        return mixed + post.to(dt).unsqueeze(-1) * y.unsqueeze(-2)


@torch.no_grad()
def residual_gain(matrices: list[torch.Tensor]) -> dict[str, float]:
    """Gain of the composite residual map H_res^(L) ... H_res^(1), per token, as in mHC.

    The forward gain is the largest absolute row sum (the most any output stream can be
    amplified), the backward gain the largest absolute column sum (the same for gradients).
    Both are 1 for doubly stochastic matrices and for the identity.
    """
    composite = None
    with torch.autocast(matrices[0].device.type, enabled=False):  # bf16 matmuls would drift
        for m in matrices:
            m = m.float()
            composite = m if composite is None else m @ composite
    return {
        "amax_fwd": composite.abs().sum(-1).amax().item(),
        "amax_bwd": composite.abs().sum(-2).amax().item(),
    }


@torch.no_grad()
def hc_diagnostics(model: nn.Module, idx: torch.Tensor) -> dict:
    """Per-layer residual RMS and, for hyper-connected models, the composite residual gain.

    Runs the uncompiled model once on idx. `block_rms[i]` is the RMS of the residual stream
    after block i (averaged over streams for HC), which shows how the stream grows with depth.
    """
    hcs = [m for m in model.modules() if isinstance(m, HyperConnection)]
    rms: list[float] = []
    hooks = [
        b.register_forward_hook(
            lambda _m, _i, out: rms.append(out.float().pow(2).mean().sqrt().item())
        )
        for b in model.blocks
    ]
    for m in hcs:
        m.record = True
    was_training = model.training
    model.eval()
    try:
        model(idx)
    finally:
        for h in hooks:
            h.remove()
        for m in hcs:
            m.record = False
        model.train(was_training)
    out = {"block_rms": rms}
    if hcs:
        mats = [m.last_res for m in hcs]
        out.update(residual_gain(mats))
        out["res_mean"] = [m.mean(dim=(0, 1)).tolist() for m in mats]
        for m in hcs:
            m.last_res = None
    return out
