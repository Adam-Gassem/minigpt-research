import numpy as np
import tiktoken

from minigpt import bytes_data as bd
from minigpt import fineweb


def test_decode_matches_tiktoken_and_marks_documents():
    enc = tiktoken.get_encoding("gpt2")
    text_a, text_b = "Héllo, world! ", "naïve café — 東京"
    tokens = enc.encode(text_a) + [fineweb.EOT] + enc.encode(text_b)
    out = bd.decode(np.array(tokens)).tobytes()
    assert out == text_a.encode() + b"\x00" + text_b.encode()


def test_byte_loader_windows(tmp_path):
    data = np.arange(1000, dtype=np.uint8) % 251
    path = tmp_path / "s.u8"
    data.tofile(path)
    loader = bd.TrainLoader([path], batch_size=4, block_size=9, seed=0)
    x, y = loader.next_batch()
    assert x.shape == (4, 9) and (x[:, 1:] == y[:, :-1]).all()
    assert loader.windows == 1000 // 10


def test_convert_round_trip(tmp_path):
    enc = tiktoken.get_encoding("gpt2")
    tokens = np.array(enc.encode("one doc") + [fineweb.EOT] + enc.encode("two"), dtype=np.uint16)
    header = np.zeros(fineweb.HEADER_INTS, dtype=np.int32)
    header[:3] = [fineweb.MAGIC, fineweb.VERSION, len(tokens)]
    src = tmp_path / "t.bin"
    with open(src, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.tobytes())
    n = bd.convert_shard(src, tmp_path / "t.u8")
    assert bd.load_bytes(tmp_path / "t.u8").tobytes() == b"one doc\x00two" and n == 11


def test_separator_counts_zero_bytes():
    counts = bd.bytes_per_target()
    assert counts[bd.SEP] == 0 and counts.sum() == 255
