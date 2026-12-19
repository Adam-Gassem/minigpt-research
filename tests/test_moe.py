import math

import pytest
import torch
import torch.nn.functional as F

from minigpt.model import GPT, GPTConfig, SwiGLU
from minigpt.moe import MoE, moe_diagnostics
from minigpt.pretrain import TrainConfig, active_params


def reference(moe: MoE, x: torch.Tensor) -> torch.Tensor:
    """Token-by-token top-k mixture, with no capacity limit."""
    flat = x.reshape(-1, x.size(-1))
    probs = moe.router(flat).softmax(-1)
    top_p, top_i = probs.topk(moe.top_k, dim=-1)
    top_p = top_p / top_p.sum(-1, keepdim=True)
    out = torch.zeros_like(flat)
    for t in range(flat.size(0)):
        for p, e in zip(top_p[t], top_i[t], strict=True):
            gate, up = (flat[t] @ moe.w_fc[e]).split(moe.hidden)
            out[t] += p * ((F.silu(gate) * up) @ moe.w_proj[e])
    return out.view_as(x)


def test_one_expert_equals_dense_swiglu():
    torch.manual_seed(0)
    dense = SwiGLU(16, bias=False)
    moe = MoE(16, dense.hidden, n_experts=1, top_k=1)
    with torch.no_grad():
        moe.w_fc.copy_(dense.fc.weight.t().unsqueeze(0))
        moe.w_proj.copy_(dense.proj.weight.t().unsqueeze(0))
    x = torch.randn(2, 5, 16)
    assert torch.allclose(moe(x), dense(x), atol=1e-5)


def test_matches_token_by_token_reference_at_eval():
    torch.manual_seed(0)
    moe = MoE(16, 8, n_experts=4, top_k=2).eval()
    x = torch.randn(3, 7, 16)
    assert torch.allclose(moe(x), reference(moe, x), atol=1e-5)


def test_capacity_drops_overflow_in_training():
    moe = MoE(8, 4, n_experts=4, top_k=1, capacity_factor=1.0)
    with torch.no_grad():  # every token prefers expert 0
        moe.router.weight.zero_()
        moe.router.weight[0] = 1.0
    x = torch.rand(1, 16, 8) + 0.1
    moe.record = True
    moe(x)
    assert moe.last_stats["dropped"] == pytest.approx(0.75)  # capacity 16 / 4 = 4 of 16 kept
    moe.eval()
    moe(x)
    assert moe.last_stats["dropped"] == 0.0


def test_aux_loss_only_in_training():
    moe = MoE(8, 4, n_experts=8, top_k=2)
    with torch.no_grad():
        moe.router.weight.zero_()  # uniform router probabilities
    aux = []
    moe(torch.randn(2, 4, 8), aux)
    assert aux[0].item() == pytest.approx(0.01 * 1.0 + 1e-3 * math.log(8) ** 2)
    moe.eval()
    moe(torch.randn(2, 4, 8), aux)
    assert len(aux) == 1


def test_moe_gpt_counts_and_is_causal():
    torch.manual_seed(0)
    cfg = GPTConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        pos="rope",
        norm="rmsnorm",
        mlp="moe",
        bias=False,
        moe_experts=4,
        moe_top_k=2,
    )
    model = GPT(cfg).eval()
    moe = model.blocks[0].mlp
    assert moe.hidden == 128 // 2  # swiglu_hidden(32) = 128, split over k = 2 experts
    total = sum(p.numel() for p in model.parameters())
    assert active_params(model) == total - 2 * moe.expert_params() // 2
    idx = torch.randint(0, 64, (1, 16))
    idx2 = idx.clone()
    idx2[0, 9] = (idx2[0, 9] + 1) % 64
    assert torch.allclose(model(idx)[0][0, :9], model(idx2)[0][0, :9], atol=1e-5)
    model.train()
    _, loss = model(idx, idx)
    loss.backward()
    assert moe.router.weight.grad.abs().sum() > 0
    d = moe_diagnostics(model, idx)
    assert len(d["moe_load"]) == 2 and abs(sum(d["moe_load"][0]) - 1) < 1e-6


def test_train_config_passes_moe_fields():
    cfg = TrainConfig(mlp="moe", moe_experts=4, moe_top_k=1, mlp_hidden=256)
    m = cfg.model_config()
    assert (m.mlp, m.moe_experts, m.moe_top_k, m.mlp_hidden) == ("moe", 4, 1, 256)
