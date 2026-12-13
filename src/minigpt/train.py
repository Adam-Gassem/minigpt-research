"""Training entry point.

Examples:
    uv run python -m minigpt.train --model bigram
    uv run python -m minigpt.train --model bigram --wandb --run-name my-first-run

Metrics always go to runs/<run-name>/metrics.csv; --wandb also streams them to wandb.
"""

from __future__ import annotations

import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import torch

from minigpt.data import get_batch, load_shakespeare
from minigpt.logging_utils import RunLogger, git_info
from minigpt.model import BigramLM, generate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dataset", choices=["shakespeare"], default="shakespeare")
    p.add_argument("--model", choices=["bigram"], default="bigram")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--log-interval", type=int, default=50, help="steps between train-loss logs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run-name", default=None, help="default: <dataset>-<model>-s<seed>-<time>")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    p.add_argument("--wandb-project", default="minigpt")
    args = p.parse_args()
    if args.run_name is None:
        args.run_name = f"{args.dataset}-{args.model}-s{args.seed}-{datetime.now():%Y%m%d-%H%M%S}"
    return args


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

    if args.dataset == "shakespeare":
        train_data, val_data, tokenizer = load_shakespeare()
        tokenizer_name = "char"
    splits = {"train": train_data, "val": val_data}
    # Bits per byte divides out the tokenizer, so models with different tokenizers compare.
    # bpb = (mean loss in nats) * tokens / (bytes * ln 2), using the val split's byte count.
    n_val_bytes = len(tokenizer.decode(val_data.tolist()).encode("utf-8"))
    bpb_factor = len(val_data) / (n_val_bytes * math.log(2))

    model = BigramLM(tokenizer.vocab_size).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"run={args.run_name} dataset={args.dataset} model={args.model} params={n_params:,} "
        f"vocab={tokenizer.vocab_size} uniform-loss=ln(V)={math.log(tokenizer.vocab_size):.3f}"
    )

    logger = RunLogger(
        run_dir=Path(args.runs_dir) / args.run_name,
        fields=[
            "tokens",
            "train_loss",
            "grad_norm",
            "lr",
            "eval_train_loss",
            "val_loss",
            "val_bpb",
            "elapsed_s",
        ],
        config={
            **vars(args),
            "tokenizer": tokenizer_name,
            "vocab_size": tokenizer.vocab_size,
            "n_train_tokens": len(train_data),
            "n_val_tokens": len(val_data),
            "n_val_bytes": n_val_bytes,
            "n_params": n_params,
            **git_info(),
        },
        tags=[args.dataset, args.model],
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        run_name=args.run_name,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    tokens_per_step = args.batch_size * args.block_size

    t0 = time.perf_counter()
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0:
            losses = estimate_loss(model, splits, args, eval_gen)
            elapsed = time.perf_counter() - t0
            logger.log(
                step,
                tokens=step * tokens_per_step,
                eval_train_loss=losses["train"],
                val_loss=losses["val"],
                val_bpb=losses["val"] * bpb_factor,
                elapsed_s=elapsed,
            )
            print(
                f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| val bpb {losses['val'] * bpb_factor:.4f} | {elapsed:.1f}s"
            )
        if step == args.steps:
            break

        x, y = get_batch(train_data, args.batch_size, args.block_size, args.device, train_gen)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # max_norm=inf: measure the total gradient norm without clipping (clipping comes later).
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"))
        optimizer.step()

        # .item() forces a CPU-GPU sync, so only read values back every log_interval steps.
        if step % args.log_interval == 0:
            logger.log(
                step,
                tokens=(step + 1) * tokens_per_step,
                train_loss=loss.item(),
                grad_norm=grad_norm.item(),
                lr=optimizer.param_groups[0]["lr"],
                elapsed_s=time.perf_counter() - t0,
            )

    prompt = torch.tensor([tokenizer.encode("\n")], device=args.device)
    sample = tokenizer.decode(generate(model, prompt, max_new_tokens=300)[0].tolist())
    print("\n--- sample ---\n" + sample)
    # The checkpoint stores the vocabulary too, so it can be decoded without the dataset.
    torch.save(
        {"model": model.state_dict(), "itos": tokenizer.itos, "config": vars(args)},
        logger.run_dir / "model.pt",
    )
    logger.summary(
        final_val_loss=losses["val"], final_val_bpb=losses["val"] * bpb_factor, sample=sample
    )
    logger.close()
    print(f"\nlogs: {logger.run_dir}/metrics.csv")


if __name__ == "__main__":
    main()
