"""The modern-baseline switches: RoPE, RMSNorm, SwiGLU, no biases."""

import math

import pytest
import torch

from minigpt.model import GPT, MLP, GPTConfig, Rotary, SwiGLU, swiglu_hidden

V = 65
MODERN = dict(pos="rope", norm="rmsnorm", mlp="swiglu", bias=False)
VARIANTS = [{}, dict(pos="rope"), dict(pos="rope", norm="rmsnorm"), MODERN]


def tiny_gpt(**overrides) -> GPT:
    torch.manual_seed(0)
    config = dict(vocab_size=V, block_size=32, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    return GPT(GPTConfig(**{**config, **overrides}))


def test_rope_scores_depend_only_on_relative_position():
    rot = Rotary(head_dim=8, block_size=64)
    q, k = torch.randn(8), torch.randn(8)

    def score(m, n):  # query at position m, key at position n
        qs = rot(q.expand(1, 1, 64, 8))[0, 0, m]
        ks = rot(k.expand(1, 1, 64, 8))[0, 0, n]
        return qs @ ks

    torch.testing.assert_close(score(10, 7), score(40, 37))
    torch.testing.assert_close(score(5, 5), q @ k)  # zero offset: no change at all
    assert not torch.isclose(score(10, 7), score(10, 2))


def test_rope_preserves_vector_length():
    x = torch.randn(2, 3, 16, 8)
    torch.testing.assert_close(Rotary(8, 16)(x).norm(dim=-1), x.norm(dim=-1))


def test_swiglu_matches_gelu_mlp_parameters():
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    for c in (384, 512, 768):
        assert swiglu_hidden(c) % 64 == 0
        assert abs(n(SwiGLU(c, bias=False)) / n(MLP(c, bias=False)) - 1) < 0.05


@pytest.mark.parametrize("overrides", VARIANTS)
def test_every_variant_is_causal_and_starts_near_uniform(overrides):
    model = tiny_gpt(**overrides).eval()
    idx = torch.randint(V, (4, 32))
    _, loss = model(idx, torch.randint(V, (4, 32)))  # targets independent of the inputs
    assert abs(loss.item() - math.log(V)) < 0.05
    idx2 = idx.clone()
    idx2[:, 20] = (idx2[:, 20] + 1) % V
    torch.testing.assert_close(model(idx)[0][:, :20], model(idx2)[0][:, :20])


def test_switches_change_the_modules():
    model = tiny_gpt(**MODERN)
    assert model.pos_emb is None
    assert isinstance(model.ln_f, torch.nn.RMSNorm)
    assert isinstance(model.blocks[0].mlp, SwiGLU)
    assert all(m.bias is None for m in model.modules() if isinstance(m, torch.nn.Linear))


def test_unknown_switch_values_are_rejected():
    for bad in (dict(pos="alibi"), dict(norm="batchnorm"), dict(mlp="relu")):
        with pytest.raises(ValueError):
            tiny_gpt(**bad)


def test_modern_model_overfits_one_batch():
    model = tiny_gpt(**MODERN)
    idx = torch.randint(V, (4, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        _, loss = model(idx[:, :-1], idx[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1
