"""Training entry point.

Example:
    uv run python -m minigpt.train --model bigram
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from minigpt.data import get_batch, load_shakespeare
from minigpt.model import BigramLM, generate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", choices=["bigram"], default="bigram")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def estimate_loss(model, splits, args, generator) -> dict[str, float]:
    """Average loss over `eval_iters` random batches per split (a single batch is too noisy)."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [
            model(*get_batch(data, args.batch_size, args.block_size, args.device, generator))[1]
            for _ in range(args.eval_iters)
        ]
        out[name] = torch.stack(losses).mean().item()
    model.train()
    return out


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    train_gen = torch.Generator().manual_seed(args.seed)
    # Separate random stream for evaluation, so evaluating doesn't change the training batches.
    eval_gen = torch.Generator().manual_seed(args.seed + 1)

    train_data, val_data, tokenizer = load_shakespeare()
    splits = {"train": train_data, "val": val_data}

    model = BigramLM(tokenizer.vocab_size).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"model={args.model} params={n_params:,} vocab={tokenizer.vocab_size} "
        f"uniform-loss=ln(V)={math.log(tokenizer.vocab_size):.3f}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    t0 = time.perf_counter()
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0:
            losses = estimate_loss(model, splits, args, eval_gen)
            print(
                f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| {time.perf_counter() - t0:.1f}s"
            )
        if step == args.steps:
            break
        x, y = get_batch(train_data, args.batch_size, args.block_size, args.device, train_gen)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    prompt = torch.tensor([tokenizer.encode("\n")], device=args.device)
    sample = generate(model, prompt, max_new_tokens=300)[0].tolist()
    print("\n--- sample ---\n" + tokenizer.decode(sample))


if __name__ == "__main__":
    main()
