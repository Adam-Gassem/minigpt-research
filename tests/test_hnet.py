import torch

from minigpt.hnet import HNet, HNetConfig, chunk, dechunk, ratio_loss, smooth


def tiny(**kw):
    cfg = dict(block_size=128, d_outer=64, n_encoder=1, n_decoder=1, d_state=16, d_main=128,
               n_main=2, n_head=2)  # fmt: skip
    return HNet(HNetConfig(**{**cfg, **kw}))


def test_chunk_then_dechunk_maps_bytes_to_their_chunk():
    x = torch.arange(10.0).view(1, 10, 1).expand(1, 10, 2).contiguous()
    b = torch.tensor([[1, 0, 0, 1, 0, 1, 1, 0, 0, 0]], dtype=torch.bool)
    p = torch.where(b, 0.9, 0.1)
    chunks, probs, valid = chunk(x, p, b, multiple=8)
    assert chunks.shape == (1, 8, 2) and valid.sum() == 4
    assert chunks[0, :4, 0].tolist() == [0.0, 3.0, 5.0, 6.0]
    assert chunks[0, 4:].abs().sum() == 0 and torch.allclose(probs[0, :4], torch.tensor(0.9))
    out = dechunk(chunks, p, b)
    assert out[0, :, 0].tolist() == [0, 0, 0, 3, 3, 5, 6, 6, 6, 6]  # STE forward value is 1


def test_smoothing_matches_the_recurrence():
    torch.manual_seed(0)
    z = torch.randn(2, 70, 3)
    probs = torch.rand(2, 70)
    probs[:, 0] = 1.0
    ref, prev = [], torch.zeros(2, 3)
    for k in range(70):
        prev = probs[:, k, None] * z[:, k] + (1 - probs[:, k, None]) * prev
        ref.append(prev)
    assert torch.allclose(smooth(z, probs), torch.stack(ref, 1), atol=1e-4)


def test_ratio_loss_is_one_at_target():
    N = 6.0
    b = torch.zeros(600, dtype=torch.bool)
    b[::6] = True
    p = torch.full((600,), 1 / N)
    assert torch.allclose(ratio_loss(p, b, N), torch.tensor(1.0))
    assert ratio_loss(torch.ones(600), torch.ones(600, dtype=torch.bool), N) > 1


def test_hnet_is_causal_and_routes_gradient_to_router():
    torch.manual_seed(0)
    model = tiny()
    idx = torch.randint(1, 256, (2, 128))
    logits, _ = model(idx)
    assert logits.shape == (2, 128, 256)
    idx2 = idx.clone()
    idx2[:, 90] = (idx2[:, 90] + 7) % 256
    logits2, _ = model(idx2)
    assert torch.allclose(logits[:, :90], logits2[:, :90], atol=1e-5)
    model.train()
    _, loss = model(idx[:, :-1], idx[:, 1:])
    loss.backward()
    assert model.w_q.weight.grad.abs().sum() > 0  # through the STE and the smoothing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_hnet_learns_a_repeating_pattern():
    torch.manual_seed(0)
    model = tiny()
    text = torch.tensor(list(b"the cat sat on the mat. " * 12)[:129])
    x, y = text[None, :-1], text[None, 1:]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first / 3


def test_stage_params_partition():
    model = tiny()
    groups = model.stage_params()
    assert len(groups["outer"]) + len(groups["main"]) == len(list(model.parameters()))


def test_chunk_cap_bounds_length():
    x = torch.randn(1, 256, 4)
    b = torch.ones(1, 256, dtype=torch.bool)
    chunks, _, _ = chunk(x, torch.ones(1, 256), b, multiple=64, cap=128)
    assert chunks.shape[1] == 128
    assert dechunk(chunks, torch.ones(1, 256), b).shape == (1, 256, 4)


def test_short_sequences_shorter_than_the_padding_multiple():
    # generation starts from a prompt of a few bytes: fewer than `multiple` positions
    model = tiny().eval()
    logits, _ = model(torch.tensor([list(b"The meaning")]))
    assert logits.shape == (1, 11, 256)


def test_space_chunking_starts_a_chunk_at_every_word():
    from minigpt.hnet import space_boundaries

    text = list(b"the cat, sat")
    b = space_boundaries(torch.tensor([text]))[0].tolist()
    starts = [i for i, v in enumerate(b) if v]
    assert starts == [0, 4, 9]
    model = tiny(chunking="space").eval()
    logits, _ = model(torch.tensor([text]))
    assert logits.shape == (1, len(text), 256)
