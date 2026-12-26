import pytest
import torch

from minigpt.mamba import Mamba2, segsum, ssd, ssd_reference


def random_inputs(B=2, T=50, H=3, P=4, N=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, H, P, generator=g, dtype=torch.float64)
    a = -torch.rand(B, T, H, generator=g, dtype=torch.float64)  # dt * A <= 0
    b = torch.randn(B, T, H, N, generator=g, dtype=torch.float64)
    c = torch.randn(B, T, H, N, generator=g, dtype=torch.float64)
    return x, a, b, c


def test_segsum():
    a = torch.tensor([1.0, 2.0, 3.0])
    s = segsum(a)
    assert s[2, 0] == 5.0 and s[2, 2] == 0.0 and s[1, 0] == 2.0
    assert torch.isinf(s[0, 1]) and s[0, 1] < 0


@pytest.mark.parametrize("chunk", [1, 7, 16, 64])
def test_chunked_scan_matches_recurrence(chunk):
    x, a, b, c = random_inputs()
    ref = ssd_reference(x, a, b, c)
    out = ssd(x, a, b, c, chunk=chunk).double()
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)


def test_scan_is_causal():
    x, a, b, c = random_inputs(T=40)
    y = ssd(x, a, b, c, chunk=16)
    x2 = x.clone()
    x2[:, 30:] += 1.0
    y2 = ssd(x2, a, b, c, chunk=16)
    assert torch.allclose(y[:, :30], y2[:, :30])
    assert not torch.allclose(y[:, 30:], y2[:, 30:])


def test_mamba_layer_is_causal_and_trains():
    torch.manual_seed(0)
    layer = Mamba2(32, d_state=8, head_dim=16, chunk=8)
    u = torch.randn(2, 37, 32)
    y = layer(u)
    assert y.shape == u.shape
    u2 = u.clone()
    u2[:, 20] += 1.0
    y2 = layer(u2)
    assert torch.allclose(y[:, :20], y2[:, :20], atol=1e-6)
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def test_dt_init_range_and_no_decay():
    layer = Mamba2(64, head_dim=16)
    dt = torch.nn.functional.softplus(layer.dt_bias)
    assert dt.min() >= 1e-3 - 1e-6 and dt.max() <= 0.1 + 1e-6
    assert layer.A_log._no_decay and layer.D._no_decay and layer.dt_bias._no_decay
