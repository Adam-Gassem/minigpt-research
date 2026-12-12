"""Datasets and batching.

Phase 1 uses character-level Tiny Shakespeare (~1.1M characters, 65-symbol vocabulary).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import torch

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


class CharTokenizer:
    """Maps each distinct character of a corpus to an integer id."""

    def __init__(self, text: str) -> None:
        self.itos: list[str] = sorted(set(text))
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def load_shakespeare(
    data_dir: str | Path = "data", val_fraction: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor, CharTokenizer]:
    """Download Tiny Shakespeare if needed and return (train_ids, val_ids, tokenizer).

    The split is contiguous (first 90% / last 10%) rather than random, so validation text
    is never seen during training, not even as overlapping windows.
    """
    path = Path(data_dir) / "shakespeare" / "input.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # download the file itself if it doesn't exist
        urllib.request.urlretrieve(SHAKESPEARE_URL, path)
    text = path.read_text(encoding="utf-8")

    tokenizer = CharTokenizer(text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n_train = int(len(ids) * (1 - val_fraction))
    return ids[:n_train], ids[n_train:], tokenizer


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `batch_size` random windows; targets are the inputs shifted by one position.

    Returns x, y of shape (batch_size, block_size), where y[b, t] = data[start_b + t + 1],
    so position t is trained to predict the next token.
    """
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    offsets = starts[:, None] + torch.arange(block_size)  # (B, T) index grid, no Python loop
    x, y = data[offsets], data[offsets + 1]
    if torch.device(device).type == "cuda":
        # Pinned host memory allows an asynchronous copy that overlaps with GPU compute.
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
            device, non_blocking=True
        )
    return x.to(device), y.to(device)
