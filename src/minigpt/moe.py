"""Mixture of experts (MoE) feed-forward layer with top-k routing.

A dense block sends every token through one MLP. An MoE block holds E expert MLPs and a
router, a linear map from the token to E scores; each token goes through only its k
best-scoring experts, and their outputs are summed, weighted by the renormalised router
probabilities. Total parameters grow with E, compute per token only with k.

With experts of hidden width h/k ("fine-grained" experts), top-k routing costs the same
FLOPs per token as one dense MLP of width h: the comparison at matched compute.

Routing is learned, and without pressure the router sends most tokens to the few experts
that happen to be good early, which then get better still. Two auxiliary losses counter
that:
  * load balancing (Switch Transformer, Fedus et al. 2021): E * sum_e f_e P_e, where f_e is
    the fraction of assignments that go to expert e and P_e its mean router probability.
    It is minimised (= 1) by a uniform spread.
  * router z-loss (ST-MoE, Zoph et al. 2022): the mean squared log-sum-exp of the router
    logits, which keeps them small and the softmax numerically stable.

Dispatch uses a fixed capacity per expert, so every tensor has a static shape and the layer
compiles: each expert takes at most ceil(capacity_factor * k * N / E) assignments per batch
of N tokens, first choices before second choices; assignments beyond that are dropped (the
token keeps its residual stream and the other expert). At evaluation, capacity is N, so
nothing is dropped and validation scores are exact.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoE(nn.Module):
    def __init__(
        self,
        n_embd: int,
        hidden: int,
        n_experts: int = 8,
        top_k: int = 2,
        capacity_factor: float = 1.25,
        balance_coef: float = 0.01,
        z_coef: float = 1e-3,
    ) -> None:
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError(f"need 1 <= top_k <= n_experts, got {top_k}, {n_experts}")
        self.n_experts, self.top_k, self.hidden = n_experts, top_k, hidden
        self.capacity_factor, self.balance_coef, self.z_coef = capacity_factor, balance_coef, z_coef
        self.router = nn.Linear(n_embd, n_experts, bias=False)
        # SwiGLU experts, stored as batched matrices: (E, C, 2h) for gate+up, (E, h, C) down
        self.w_fc = nn.Parameter(torch.randn(n_experts, n_embd, 2 * hidden) * 0.02)
        self.w_proj = nn.Parameter(torch.randn(n_experts, hidden, n_embd) * 0.02)
        self.record = False  # set by moe_diagnostics, on the uncompiled model only
        self.last_stats: dict | None = None

    def capacity(self, n_tokens: int) -> int:
        if not self.training:
            return n_tokens  # a token picks distinct experts, so no expert gets more than N
        return math.ceil(self.capacity_factor * self.top_k * n_tokens / self.n_experts)

    def forward(self, x: torch.Tensor, aux: list | None = None) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])  # (N, C)
        N, E, k = flat.size(0), self.n_experts, self.top_k
        logits = self.router(flat).float()  # (N, E)
        probs = logits.softmax(dim=-1)
        top_p, top_i = probs.topk(k, dim=-1)  # (N, k)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)

        # k-major order, so every token's first choice is placed before any second choice
        expert = top_i.t().reshape(-1)  # (kN,)
        onehot = F.one_hot(expert, E)  # (kN, E)
        position = ((onehot.cumsum(dim=0) - 1) * onehot).sum(dim=-1)  # rank within its expert
        cap = self.capacity(N)
        keep = position < cap
        dump = E * cap  # dropped assignments all go to one extra slot that is thrown away
        slot = torch.where(keep, expert * cap + position, torch.full_like(position, dump))

        buf = flat.new_zeros(E * cap + 1, shape[-1])
        buf = buf.index_copy(0, slot, flat.repeat(k, 1))
        h = torch.bmm(buf[:dump].view(E, cap, -1), self.w_fc.to(flat.dtype))
        gate, up = h.split(self.hidden, dim=-1)
        out = torch.bmm(F.silu(gate) * up, self.w_proj.to(flat.dtype))  # (E, cap, C)
        out = torch.cat([out.reshape(E * cap, -1), out.new_zeros(1, shape[-1])])
        weight = (top_p.t().reshape(-1) * keep).to(out.dtype).unsqueeze(-1)
        y = (out[slot] * weight).view(k, N, -1).sum(dim=0)

        if aux is not None and self.training:
            frac = onehot.float().mean(dim=0)  # f_e, sums to 1
            balance = E * (frac * probs.mean(dim=0)).sum()  # 1 when f and P are uniform
            z = torch.logsumexp(logits, dim=-1).pow(2).mean()
            aux.append(self.balance_coef * balance + self.z_coef * z)
        if self.record:
            load = onehot.float().sum(dim=0) / (k * N)
            self.last_stats = {
                "load": load.tolist(),
                "dropped": 1 - keep.float().mean().item(),
            }
        return y.view(shape)

    def expert_params(self) -> int:
        return self.w_fc.numel() + self.w_proj.numel()


@torch.no_grad()
def moe_diagnostics(model: nn.Module, idx: torch.Tensor) -> dict:
    """Per-layer expert load (fraction of assignments) and drop rate, at training capacity."""
    moes = [m for m in model.modules() if isinstance(m, MoE)]
    if not moes:
        return {}
    for m in moes:
        m.record = True
    was_training = model.training
    model.train()  # training capacity, to measure how many assignments would be dropped
    try:
        model(idx)
    finally:
        for m in moes:
            m.record = False
        model.train(was_training)
    loads = [m.last_stats["load"] for m in moes]
    n = moes[0].n_experts
    return {
        "moe_load": loads,
        "moe_max_load": max(max(lo) for lo in loads) * n,  # 1 = perfectly balanced
        "moe_dropped": sum(m.last_stats["dropped"] for m in moes) / len(moes),
    }
