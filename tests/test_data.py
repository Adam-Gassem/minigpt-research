import torch

from minigpt.data import CharTokenizer, get_batch


def test_tokenizer_roundtrip():
    text = "To be, or not to be:\nthat is the question."
    tok = CharTokenizer(text)
    assert tok.vocab_size == len(set(text))
    assert tok.decode(tok.encode(text)) == text


def test_get_batch_targets_are_inputs_shifted_by_one():
    data = torch.arange(100)
    x, y = get_batch(data, batch_size=8, block_size=16, generator=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (8, 16)
    assert torch.equal(y[:, :-1], x[:, 1:])  # overlapping part of the window agrees
    assert torch.equal(y, x + 1)  # with data = arange, the next token is literally +1


def test_get_batch_never_reads_past_the_end():
    data = torch.arange(20)
    for seed in range(50):
        _, y = get_batch(data, 4, 19, generator=torch.Generator().manual_seed(seed))
        assert y.max() < len(data)
