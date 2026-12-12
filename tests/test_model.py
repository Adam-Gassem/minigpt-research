import math

import torch

from minigpt.model import BigramLM, generate

V = 65


def test_bigram_shapes():
    model = BigramLM(V)
    idx = torch.randint(V, (4, 32))
    logits, loss = model(idx, idx)
    assert logits.shape == (4, 32, V)
    assert loss.ndim == 0


def test_bigram_initial_loss_is_near_uniform():
    torch.manual_seed(0)
    model = BigramLM(V)
    idx = torch.randint(V, (16, 64))
    _, loss = model(idx, torch.randint(V, (16, 64)))
    assert abs(loss.item() - math.log(V)) < 0.05


def test_bigram_can_overfit_one_batch():
    """If a model can't memorise a single batch, the bug is in the model or the loop."""
    torch.manual_seed(0)
    model = BigramLM(V)
    x = torch.randint(V, (1, 8))
    y = (x + 1) % V  # deterministic next token per input: perfectly learnable
    opt = torch.optim.AdamW(model.parameters(), lr=0.5)
    for _ in range(200):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.01


def test_generate_appends_tokens():
    model = BigramLM(V)
    out = generate(model, torch.zeros((2, 3), dtype=torch.long), max_new_tokens=5, top_k=10)
    assert out.shape == (2, 8)
