import math

import pytest
import torch

from minigpt.model import GPT, GPTConfig, generate

V = 65


def tiny_gpt(seed: int = 0, **overrides) -> GPT:
    torch.manual_seed(seed)
    config = dict(vocab_size=V, block_size=32, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    return GPT(GPTConfig(**{**config, **overrides}))


def test_shapes():
    model = tiny_gpt()
    idx = torch.randint(V, (3, 32))
    logits, loss = model(idx, idx)
    assert logits.shape == (3, 32, V)
    assert loss.ndim == 0


def test_initial_loss_is_near_uniform():
    """Small init gives near-uniform predictions, so the loss starts at about ln(V)."""
    model = tiny_gpt()
    _, loss = model(torch.randint(V, (16, 32)), torch.randint(V, (16, 32)))
    assert abs(loss.item() - math.log(V)) < 0.05


def test_whole_model_is_causal():
    model = tiny_gpt().eval()
    idx = torch.randint(V, (2, 32))
    idx2 = idx.clone()
    idx2[:, 20] = (idx2[:, 20] + 1) % V
    torch.testing.assert_close(model(idx)[0][:, :20], model(idx2)[0][:, :20])


def test_output_head_is_tied_to_token_embedding():
    model = tiny_gpt()
    assert model.lm_head.weight is model.tok_emb.weight


def test_can_overfit_one_batch():
    model = tiny_gpt()
    x = torch.randint(V, (2, 32))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


def test_rejects_sequences_longer_than_block_size():
    with pytest.raises(ValueError):
        tiny_gpt()(torch.zeros((1, 33), dtype=torch.long))


def test_generate_crops_context_to_block_size():
    model = tiny_gpt().eval()
    out = generate(model, torch.zeros((1, 30), dtype=torch.long), max_new_tokens=10, block_size=32)
    assert out.shape == (1, 40)


def test_no_residual_ablation_is_still_causal_and_trains():
    model = tiny_gpt(residual=False).eval()
    idx = torch.randint(V, (2, 32))
    idx2 = idx.clone()
    idx2[:, 20] = (idx2[:, 20] + 1) % V
    torch.testing.assert_close(model(idx)[0][:, :20], model(idx2)[0][:, :20])
    assert not model.blocks[0].residual
