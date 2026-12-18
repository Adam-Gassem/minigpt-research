import numpy as np
import pytest
import tiktoken
import torch

from minigpt.fineweb import (
    EOT,
    HEADER_INTS,
    MAGIC,
    VERSION,
    TrainLoader,
    load_shard,
    token_bytes,
    val_windows,
)


def write_shard(path, tokens):
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[:3] = MAGIC, VERSION, len(tokens)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(tokens, dtype=np.uint16).tobytes())


def test_load_shard_reads_tokens_and_checks_header(tmp_path):
    write_shard(tmp_path / "a.bin", [1, 2, 3, 50256])
    assert load_shard(tmp_path / "a.bin").tolist() == [1, 2, 3, 50256]
    np.zeros(HEADER_INTS, dtype=np.int32).tofile(tmp_path / "bad.bin")
    with pytest.raises(ValueError):
        load_shard(tmp_path / "bad.bin")


def test_loader_visits_every_window_once_across_shards(tmp_path):
    # tokens are their own positions, so each window can be identified by its first token
    write_shard(tmp_path / "a.bin", range(0, 50))  # 50 // 5 = 10 windows, 0 leftover
    write_shard(tmp_path / "b.bin", range(1000, 1023))  # 4 windows, 3 tokens left over
    loader = TrainLoader([tmp_path / "a.bin", tmp_path / "b.bin"], batch_size=2, block_size=4)
    assert loader.windows == 14
    starts = []
    for _ in range(7):
        x, y = loader.next_batch()
        assert x.shape == y.shape == (2, 4)
        assert torch.equal(y[:, :-1], x[:, 1:])  # targets are inputs shifted by one
        assert torch.equal(y[:, -1], x[:, -1] + 1)  # windows are contiguous text
        starts += x[:, 0].tolist()
    assert sorted(starts) == list(range(0, 50, 5)) + list(range(1000, 1020, 5))
    with pytest.raises(StopIteration):
        loader.next_batch()


def test_loader_order_depends_only_on_seed(tmp_path):
    write_shard(tmp_path / "a.bin", range(400))

    def first_batch(seed):
        return TrainLoader([tmp_path / "a.bin"], 4, 8, seed=seed).next_batch()[0]

    assert torch.equal(first_batch(0), first_batch(0))
    assert not torch.equal(first_batch(0), first_batch(1))


def test_token_bytes_matches_utf8_length():
    enc = tiktoken.get_encoding("gpt2")
    text = "Résumé: naïve café — 東京 🙂\n  spaced"
    ids = enc.encode(text)
    table = token_bytes()
    assert table[ids].sum().item() == len(text.encode("utf-8"))
    assert table[EOT].item() == 0
    assert len(token_bytes(50304)) == 50304


def test_val_windows_do_not_overlap(tmp_path):
    write_shard(tmp_path / "v.bin", range(100))
    w = val_windows(tmp_path / "v.bin", n_tokens=40, block_size=8)
    assert w.shape == (5, 9)
    assert w[:, 0].tolist() == [0, 9, 18, 27, 36]
    with pytest.raises(ValueError):
        val_windows(tmp_path / "v.bin", n_tokens=200, block_size=8)
