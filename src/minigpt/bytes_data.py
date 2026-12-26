"""FineWeb as raw UTF-8 bytes, for the byte-level H-Net.

GPT-2's byte-pair encoding is reversible, so decoding the token shards of `minigpt.fineweb`
gives back the exact text the BPE models were trained and scored on. We decode once and
store one uint8 per byte. The end-of-text marker between documents becomes the byte 0x00,
which never occurs in the text itself (the converter checks this on every shard), so the
byte vocabulary is exactly 256.

Validation is the byte stream behind the same first validation tokens the BPE models use,
cut into non-overlapping windows. As for the BPE models, a document separator is predicted
and its loss counted, but it adds no bytes to the bits-per-byte denominator.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from minigpt import fineweb

SEP = 0  # document separator: the byte that replaces <|endoftext|>
NUL_TOKEN = 188  # the one GPT-2 token that decodes to a 0x00 byte


def token_table() -> tuple[np.ndarray, np.ndarray]:
    """All GPT-2 tokens' bytes concatenated, and each token's offset into them."""
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    pieces = [enc.decode_single_token_bytes(i) for i in range(fineweb.VOCAB_SIZE)]
    pieces[fineweb.EOT] = bytes([SEP])
    lengths = np.array([len(p) for p in pieces], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return np.frombuffer(b"".join(pieces), dtype=np.uint8), offsets


def decode(tokens: np.ndarray, table: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Token ids -> their bytes as one uint8 array (vectorised gather)."""
    flat, offsets = table if table is not None else token_table()
    lengths = np.diff(np.append(offsets, len(flat)))
    tokens = np.asarray(tokens, dtype=np.int64)
    n = lengths[tokens]
    starts = np.repeat(offsets[tokens] - (np.cumsum(n) - n), n)  # per output byte
    return flat[starts + np.arange(int(n.sum()))]


def convert_shard(src: Path, dst: Path, chunk_tokens: int = 10_000_000) -> int:
    """Decode one token shard to a raw byte file; returns the number of bytes written."""
    tokens = fineweb.load_shard(src)
    if (tokens == NUL_TOKEN).any():
        raise ValueError(f"{src} contains a 0x00 byte, which is reserved for the separator")
    table = token_table()
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(dst.with_suffix(".tmp"), "wb") as f:
        for i in range(0, len(tokens), chunk_tokens):
            out = decode(tokens[i : i + chunk_tokens], table)
            f.write(out.tobytes())
            total += len(out)
    dst.with_suffix(".tmp").rename(dst)
    return total


def byte_path(data_dir: str | Path, split: str, index: int) -> Path:
    return (
        Path(data_dir)
        / "fineweb10B-bytes"
        / fineweb.shard_name(split, index).replace(".bin", ".u8")
    )


def prepare(data_dir: str | Path = "data", train_shards: int = 4) -> None:
    """Decode the validation shard and the first `train_shards` training shards (~440 MB each)."""
    names = [("val", 0)] + [("train", i) for i in range(1, train_shards + 1)]
    for split, i in names:
        dst = byte_path(data_dir, split, i)
        if not dst.exists():
            src = Path(data_dir) / "fineweb10B" / fineweb.shard_name(split, i)
            print(f"{src.name}: {convert_shard(src, dst):,} bytes")


def load_bytes(path: str | Path) -> np.ndarray:
    return np.memmap(path, dtype=np.uint8, mode="r")


def val_windows(
    data_dir: str | Path, val_tokens: int, block_size: int, bpe_block: int = 1024
) -> torch.Tensor:
    """The bytes of the BPE models' validation tokens as (N, block_size + 1) windows.

    The BPE models read the first (val_tokens // bpe_block) * (bpe_block + 1) validation
    tokens; we take the bytes of exactly those tokens and cut them into windows.
    """
    tokens = fineweb.load_shard(Path(data_dir) / "fineweb10B" / fineweb.shard_name("val", 0))
    n_tokens = (val_tokens // bpe_block) * (bpe_block + 1)
    data = decode(tokens[:n_tokens])
    win = block_size + 1
    n = len(data) // win
    return torch.from_numpy(data[: n * win].astype(np.int64)).view(n, win)


def bytes_per_target() -> torch.Tensor:
    """Bytes each target id contributes to bits per byte: 1, except 0 for the separator."""
    counts = torch.ones(256, dtype=torch.int64)
    counts[SEP] = 0
    return counts


class TrainLoader(fineweb.TrainLoader):
    """`fineweb.TrainLoader` over byte shards: non-repeating seeded windows of bytes."""

    def __init__(self, shards: list[Path], batch_size: int, block_size: int, seed: int = 0,
                 device: str | torch.device = "cpu") -> None:  # fmt: skip
        super().__init__(shards, batch_size, block_size, seed, device, load=load_bytes)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Decode FineWeb GPT-2 shards to raw bytes.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-shards", type=int, default=4, help="~440M bytes each")
    args = parser.parse_args()
    prepare(args.data_dir, args.train_shards)
