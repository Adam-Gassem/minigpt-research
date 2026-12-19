import pytest
import torch

from minigpt.model import GPT, GPTConfig
from minigpt.pretrain import TrainConfig, flops_per_token


def cfg(**kw) -> GPTConfig:
    base = dict(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        pos="rope",
        norm="rmsnorm",
        mlp="swiglu",
        bias=False,
    )
    return GPTConfig(**{**base, **kw})


def test_loop_applies_the_same_blocks_again():
    torch.manual_seed(0)
    looped = GPT(cfg(n_loop=3)).eval()
    idx = torch.randint(0, 64, (2, 16))
    x = looped.tok_emb(idx)
    for _ in range(3):
        for b in looped.blocks:
            x = b(x)
    expected = looped.lm_head(looped.ln_f(x))
    assert torch.allclose(looped(idx)[0], expected, atol=1e-5)


def test_loop_shares_parameters_and_is_causal():
    one, three = GPT(cfg()), GPT(cfg(n_loop=3))
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(one) == n(three)
    idx = torch.randint(0, 64, (1, 16))
    idx2 = idx.clone()
    idx2[0, 12] = (idx2[0, 12] + 1) % 64
    three.eval()
    assert torch.allclose(three(idx)[0][0, :12], three(idx2)[0][0, :12], atol=1e-5)


def test_looped_flops_count_blocks_per_loop():
    c1 = TrainConfig(
        n_layer=2,
        n_head=2,
        n_embd=32,
        block_size=16,
        vocab_size=64,
        pos="rope",
        norm="rmsnorm",
        mlp="swiglu",
        bias=False,
    )
    c2 = TrainConfig(**{**c1.__dict__, "n_loop": 2})
    c4 = TrainConfig(**{**c1.__dict__, "n_layer": 4})
    f1, f2, f4 = (flops_per_token(GPT(c.model_config()), c) for c in (c1, c2, c4))
    assert f2 > f1
    assert f2 == pytest.approx(f4)  # 2 layers x 2 loops costs the same as 4 layers


def test_bad_loop_count():
    with pytest.raises(ValueError):
        GPT(cfg(n_loop=0))
