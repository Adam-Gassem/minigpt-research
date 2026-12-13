"""Analysis behind the website's figures: dataset statistics, baselines and the learned bigram.

Every number on the site that isn't read straight from a training log is computed here.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from minigpt.data import load_shakespeare
from minigpt.model import BigramLM


def pair_counts(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """C[i, j] = number of times token j directly follows token i."""
    counts = torch.zeros(vocab_size, vocab_size)
    counts.index_put_((ids[:-1], ids[1:]), torch.ones(len(ids) - 1), accumulate=True)
    return counts


def nll(probs: torch.Tensor, ids: torch.Tensor) -> float:
    """Mean negative log-likelihood (nats) of a bigram table P[prev, next] on a sequence."""
    return -torch.log(probs[ids[:-1], ids[1:]]).mean().item()


def shakespeare_report(checkpoint: Path | None, data_dir: str | Path = "data") -> dict:
    train, val, tok = load_shakespeare(data_dir)
    V = tok.vocab_size
    text = (Path(data_dir) / "shakespeare" / "input.txt").read_text(encoding="utf-8")

    unigram = torch.bincount(train, minlength=V).float()
    unigram_p = unigram / unigram.sum()
    counts = pair_counts(train, V)
    count_bigram = (counts + 1) / (counts + 1).sum(1, keepdim=True)  # add-one smoothing

    report = {
        "n_chars": len(text),
        "n_bytes": len(text.encode("utf-8")),
        "n_train": len(train),
        "n_val": len(val),
        "vocab": tok.itos,
        "char_counts": unigram.int().tolist(),
        "excerpt": text[:420],
        "baselines": {
            # Ignore the input entirely: every symbol equally likely.
            "uniform": math.log(V),
            # Ignore context: predict the training frequency of each symbol.
            "unigram_val": -torch.log(unigram_p[val]).mean().item(),
            # Count every pair in the training text; the best any bigram can do on train.
            "count_bigram_train": nll(counts / counts.sum(1, keepdim=True).clamp(min=1), train),
            "count_bigram_val": nll(count_bigram, val),
        },
        "learned": None,
    }

    if checkpoint is not None and checkpoint.exists():
        ckpt = torch.load(checkpoint, map_location="cpu")
        model = BigramLM(len(ckpt["itos"]))
        model.load_state_dict(ckpt["model"])
        probs = F.softmax(model.next_token_logits.weight.detach(), dim=-1)
        report["learned"] = {
            "run": checkpoint.parent.name,
            # Full-split losses: exact, unlike the random-batch estimates logged in training.
            "train_loss": nll(probs, train),
            "val_loss": nll(probs, val),
            "probs": [[round(p, 4) for p in row] for row in probs.tolist()],
        }
    return report
