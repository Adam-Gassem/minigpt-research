import pytest
import torch

from minigpt.hyper import HyperConnection, hc_diagnostics, residual_gain, sinkhorn
from minigpt.model import GPT, GPTConfig
from minigpt.train import make_optimizer


def tiny(**kw) -> GPTConfig:
    base = dict(
        vocab_size=64,
        block_size=16,
        n_layer=3,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        pos="rope",
        norm="rmsnorm",
        mlp="swiglu",
        bias=False,
    )
    return GPTConfig(**{**base, **kw})


def test_sinkhorn_is_doubly_stochastic():
    m = sinkhorn(torch.randn(5, 4, 4))
    assert (m >= 0).all()
    assert torch.allclose(m.sum(-1), torch.ones(5, 4), atol=1e-3)
    assert torch.allclose(m.sum(-2), torch.ones(5, 4), atol=1e-5)


def test_sinkhorn_gradcheck():
    x = torch.randn(2, 3, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda z: sinkhorn(z, iters=5), (x,))


def test_hc_with_one_stream_equals_the_standard_residual():
    torch.manual_seed(0)
    base = GPT(tiny())
    hc = GPT(tiny(hc="hc", hc_streams=1))
    missing, unexpected = hc.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(".hc_" in k for k in missing)
    idx = torch.randint(0, 64, (2, 16))
    assert torch.allclose(base(idx)[0], hc(idx)[0], atol=1e-5)


def test_mhc_init_maps():
    m = HyperConnection(8, 4, layer_id=0, kind="mhc")
    pre, post, res = m.maps(torch.randn(2, 3, 4, 8))
    assert torch.allclose(pre, torch.full_like(pre, 0.25))
    assert torch.allclose(post, torch.ones_like(post))
    assert torch.allclose(res.sum(-1), torch.ones(2, 3, 4), atol=1e-3)
    assert (res.diagonal(dim1=-2, dim2=-1) > 0.9).all()


def test_hc_init_reads_one_stream():
    m = HyperConnection(8, 4, layer_id=5, kind="hc")
    pre, _, res = m.maps(torch.randn(1, 1, 4, 8))
    assert pre[0, 0].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert torch.equal(res[0, 0], torch.eye(4))


@pytest.mark.parametrize("kind", ["hc", "mhc"])
def test_hyper_connected_model_is_causal_and_learns(kind):
    torch.manual_seed(0)
    model = GPT(tiny(hc=kind))
    idx = torch.randint(0, 64, (1, 16))
    out = model(idx)[0]
    idx2 = idx.clone()
    idx2[0, 10] = (idx2[0, 10] + 1) % 64
    assert torch.allclose(out[0, :10], model(idx2)[0][0, :10], atol=1e-5)
    # the dynamic maps must receive gradients once alpha is nonzero
    _, loss = model(idx, idx)
    loss.backward()
    hc = model.blocks[0].hc_attn
    assert hc.phi.weight.grad.abs().sum() > 0 and hc.b_res.grad is not None


def test_residual_gain():
    eye = torch.eye(4).expand(2, 3, 4, 4)
    assert residual_gain([eye, eye]) == {"amax_fwd": 1.0, "amax_bwd": 1.0}
    ds = sinkhorn(torch.randn(2, 3, 4, 4))
    g = residual_gain([ds] * 10)
    assert abs(g["amax_fwd"] - 1) < 1e-2 and abs(g["amax_bwd"] - 1) < 1e-2
    assert residual_gain([2 * eye] * 3)["amax_fwd"] == pytest.approx(8.0)


@pytest.mark.parametrize("kind", ["none", "mhc"])
def test_diagnostics(kind):
    model = GPT(tiny(hc=kind))
    d = hc_diagnostics(model, torch.randint(0, 64, (2, 16)))
    assert len(d["block_rms"]) == 3
    assert ("amax_fwd" in d) == (kind != "none")
    if kind == "mhc":
        assert len(d["res_mean"]) == 6
    assert all(not m.record for m in model.modules() if isinstance(m, HyperConnection))


def test_hyper_connection_maps_are_not_decayed():
    model = GPT(tiny(hc="hc"))

    class A:
        weight_decay, lr, beta2, device = 0.1, 1e-3, 0.95, "cpu"

    decayed = {id(p) for p in make_optimizer(model, A).param_groups[0]["params"]}
    hc = model.blocks[0].hc_attn
    assert id(hc.b_res) not in decayed and id(hc.phi.weight) in decayed


def test_residual_gain_is_exact_under_autocast():
    ds = sinkhorn((-4 * (1 - torch.eye(4))).expand(1, 1, 4, 4))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        g = residual_gain([ds] * 16)
    assert g["amax_fwd"] == pytest.approx(1.0, abs=1e-4)


def test_sinkhorn_is_finite_for_extreme_logits():
    # a row spread over more than float32's exp range made the plain iteration divide 0 by 0
    z = torch.tensor([[-150.0, -150.0, -150.0], [0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    m = sinkhorn(z)
    assert torch.isfinite(m).all()
    assert torch.allclose(m.sum(-2), torch.ones(3), atol=1e-5)
