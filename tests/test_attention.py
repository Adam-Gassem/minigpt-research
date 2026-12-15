import pytest
import torch

from minigpt.model import CausalSelfAttention, causal_attention

B, T, C, H = 2, 16, 32, 4


def make_attention(seed: int = 0) -> CausalSelfAttention:
    torch.manual_seed(seed)
    return CausalSelfAttention(n_embd=C, n_head=H).eval()


def test_shape_is_preserved():
    attn = make_attention()
    x = torch.randn(B, T, C)
    assert attn(x).shape == (B, T, C)


def test_changing_a_future_token_never_changes_earlier_outputs():
    """The core property of a language model: position t may only see positions <= t."""
    attn = make_attention()
    x = torch.randn(B, T, C)
    t0 = 9
    x2 = x.clone()
    x2[:, t0] += torch.randn(B, C)  # perturb one position
    y, y2 = attn(x), attn(x2)
    torch.testing.assert_close(y[:, :t0], y2[:, :t0])  # the past is untouched
    assert not torch.allclose(y[:, t0:], y2[:, t0:])  # position t0 and later do see it


def test_gradient_never_flows_from_the_future():
    attn = make_attention()
    x = torch.randn(1, T, C, requires_grad=True)
    t = 5
    attn(x)[0, t].sum().backward()
    assert x.grad[0, t + 1 :].abs().max() == 0
    assert x.grad[0, : t + 1].abs().max() > 0


def test_fused_kernel_matches_reference():
    torch.manual_seed(0)
    q, k, v = (torch.randn(B, H, T, C // H) for _ in range(3))
    expected = causal_attention(q, k, v)
    actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_first_position_only_attends_to_itself():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 1, T, 8) for _ in range(3))
    torch.testing.assert_close(causal_attention(q, k, v)[..., 0, :], v[..., 0, :])


def test_heads_must_divide_width():
    with pytest.raises(ValueError):
        CausalSelfAttention(n_embd=30, n_head=4)
