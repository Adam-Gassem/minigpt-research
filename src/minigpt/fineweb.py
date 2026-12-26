"""FineWeb, tokenized with GPT-2's byte-pair encoding.

We use the pre-tokenized shards from modded-nanogpt (Hugging Face `kjj0/fineweb10B-gpt2`):
each holds 100M tokens of FineWeb text as uint16, documents separated by <|endoftext|>.
Training reads shards 1..N; validation always reads the first `val_tokens` tokens of the
single validation shard, so every run in the project is scored on the same text.

Bits per byte needs the number of bytes behind each token. GPT-2's encoding is reversible
at the byte level, so `token_bytes` gives each token's exact UTF-8 length; the end-of-text
marker is a document boundary, not text, and counts as 0 bytes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

REPO_ID = "kjj0/fineweb10B-gpt2"
MAGIC, VERSION, HEADER_INTS = 20240520, 1, 256
EOT = 50256  # GPT-2's <|endoftext|>
VOCAB_SIZE = 50257


def shard_name(split: str, index: int) -> str:
    return f"fineweb_{split}_{index:06d}.bin"


def download(data_dir: str | Path = "data", train_shards: int = 10) -> Path:
    """Fetch the validation shard and the first `train_shards` training shards (~200 MB each)."""
    from huggingface_hub import hf_hub_download

    local = Path(data_dir) / "fineweb10B"
    names = [shard_name("val", 0)] + [shard_name("train", i) for i in range(1, train_shards + 1)]
    for name in names:
        if not (local / name).exists():
            hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=local)
    return local


def load_shard(path: str | Path) -> np.ndarray:
    """Memory-map one shard's tokens after checking its header."""
    header = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
    if header[0] != MAGIC or header[1] != VERSION:
        raise ValueError(f"{path}: not a version-{VERSION} token shard")
    n = int(header[2])
    tokens = np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_INTS * 4, shape=(n,))
    return tokens


def token_bytes(vocab_size: int = VOCAB_SIZE) -> torch.Tensor:
    """Number of UTF-8 bytes each GPT-2 token decodes to (0 for <|endoftext|>)."""
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    lengths = [len(enc.decode_single_token_bytes(i)) for i in range(VOCAB_SIZE)]
    lengths[EOT] = 0
    lengths += [0] * (vocab_size - VOCAB_SIZE)  # padding ids never occur in the data
    return torch.tensor(lengths, dtype=torch.int64)


class TrainLoader:
    """Serves training batches without repeating any window until the data runs out.

    The token stream of all shards is cut into non-overlapping windows of `block_size + 1`
    tokens; a seeded permutation fixes the order in which they are visited. So two runs with
    the same seed see exactly the same batches, and a run of S steps sees
    S * batch_size * block_size distinct training tokens.
    """

    def __init__(
        self,
        shards: list[Path],
        batch_size: int,
        block_size: int,
        seed: int = 0,
        device: str | torch.device = "cpu",
        load=load_shard,
    ) -> None:
        self.data = [load(p) for p in shards]
        self.batch_size, self.block_size, self.device = batch_size, block_size, torch.device(device)
        win = block_size + 1
        counts = torch.tensor([len(d) // win for d in self.data])
        self.first = torch.cumsum(counts, 0) - counts  # global index of each shard's window 0
        self.order = torch.randperm(
            int(counts.sum()), generator=torch.Generator().manual_seed(seed)
        )
        self.pos = 0

    @property
    def windows(self) -> int:
        return len(self.order)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pos + self.batch_size > len(self.order):
            raise StopIteration("training data exhausted; add shards or lower the step count")
        idx = self.order[self.pos : self.pos + self.batch_size]
        self.pos += self.batch_size
        shard = torch.searchsorted(self.first, idx, right=True) - 1
        win = self.block_size + 1
        rows = [
            self.data[s][(i - self.first[s]) * win : (i - self.first[s] + 1) * win]
            for s, i in zip(shard.tolist(), idx.tolist(), strict=True)
        ]
        batch = torch.from_numpy(np.stack(rows).astype(np.int64))
        x, y = batch[:, :-1], batch[:, 1:]
        if self.device.type == "cuda":
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(
                self.device, non_blocking=True
            )
        return x, y


def val_windows(path: str | Path, n_tokens: int, block_size: int) -> torch.Tensor:
    """The first `n_tokens` of the validation shard as (N, block_size + 1) windows.

    Windows don't overlap, so every target token is scored exactly once.
    """
    data = load_shard(path)
    win = block_size + 1
    n = n_tokens // block_size
    if n * win > len(data):
        raise ValueError(f"validation shard holds fewer than {n_tokens} tokens")
    return torch.from_numpy(data[: n * win].astype(np.int64)).view(n, win)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download the FineWeb GPT-2 token shards.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-shards", type=int, default=10, help="100M tokens each")
    args = parser.parse_args()
    print(download(args.data_dir, args.train_shards))
