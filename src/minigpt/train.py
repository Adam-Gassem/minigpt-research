"""Training entry point.

Examples:
    uv run python -m minigpt.train --model bigram
    uv run python -m minigpt.train --model gpt
    uv run python -m minigpt.train --model gpt --n-layer 4 --wandb --run-name small-gpt

Each model has its own defaults (MODEL_DEFAULTS); any flag given on the command line wins.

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
from minigpt.model import GPT, BigramLM, GPTConfig, generate

# Defaults that depend on the model. The bigram has no depth to stabilise, so it trains with
# a high constant learning rate; the GPT follows the usual small-transformer recipe.
MODEL_DEFAULTS = {
    "bigram": dict(steps=3000, lr=1e-2, lr_schedule="constant", warmup_steps=0,
                   weight_decay=0.01, beta2=0.999, grad_clip=0.0),
    "gpt": dict(steps=5000, lr=1e-3, lr_schedule="cosine", warmup_steps=100,
                weight_decay=0.1, beta2=0.99, grad_clip=1.0),
}  # fmt: skip


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dataset", choices=["shakespeare"], default="shakespeare")
    p.add_argument("--model", choices=list(MODEL_DEFAULTS), default="bigram")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--lr", type=float, help="peak learning rate")
    p.add_argument("--lr-schedule", choices=["constant", "cosine"])
    p.add_argument("--warmup-steps", type=int)
    p.add_argument("--weight-decay", type=float, help="applied to weight matrices only")
    p.add_argument("--beta2", type=float, help="AdamW second-moment decay")
    p.add_argument("--grad-clip", type=float, help="max gradient norm; 0 disables clipping")
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument(
        "--no-residual", dest="residual", action="store_false", help="ablation: no skip connections"
    )
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--log-interval", type=int, default=50, help="steps between train-loss logs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--run-name", default=None, help="default: <dataset>-<model>-s<seed>-<time>")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    p.add_argument("--wandb-project", default="minigpt")
    p.add_argument("--wandb-group", default=None, help="wandb group, e.g. one per experiment")
    args = p.parse_args()
    for key, value in MODEL_DEFAULTS[args.model].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.run_name is None:
        args.run_name = f"{args.dataset}-{args.model}-s{args.seed}-{datetime.now():%Y%m%d-%H%M%S}"
    return args


def run_tags(args) -> list[str]:
    """wandb tags for filtering: dataset and model, plus depth and residual for the GPT."""
    tags = [args.dataset, args.model]
    if args.model == "gpt":
        tags += [f"L{args.n_layer}", "residual" if args.residual else "no-residual"]
    return tags


def build_model(args, vocab_size: int) -> torch.nn.Module:
    if args.model == "bigram":
        return BigramLM(vocab_size)
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        residual=args.residual,
    )
    return GPT(config)


def make_optimizer(model: torch.nn.Module, args, stages=None) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices only (not biases, norm gains or marked maps).

    `stages` optionally maps names to (parameters, lr multiplier), for models whose parts
    train at different learning rates (H-Net); each group's "lr_mult" scales the schedule.
    """
    if stages is None:
        stages = {"all": ([p for p in model.parameters() if p.requires_grad], 1.0)}
    groups = []
    for params, mult in stages.values():
        # matrices are decayed, except those marked _no_decay (e.g. hyper-connection maps)
        decay = [p for p in params if p.dim() >= 2 and not getattr(p, "_no_decay", False)]
        keep = [p for p in params if p.dim() < 2 or getattr(p, "_no_decay", False)]
        groups += [
            {"params": decay, "weight_decay": args.weight_decay, "lr_mult": mult},
            {"params": keep, "weight_decay": 0.0, "lr_mult": mult},
        ]
    fused = args.device.startswith("cuda")
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, args.beta2), fused=fused)


def lr_at(step: int, args) -> float:
    """Linear warmup, then constant or cosine decay to lr / 10 at the last step."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    if args.lr_schedule == "constant":
        return args.lr
    progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def estimate_loss(model, splits, args, generator) -> dict[str, float]:
    """Average loss over `eval_iters` random batches per split (a single batch is too noisy)."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = []
        for _ in range(args.eval_iters):
            x, y = get_batch(data, args.batch_size, args.block_size, args.device, generator)
            with autocast(args):
                losses.append(model(x, y)[1])
        out[name] = torch.stack(losses).mean().item()
    model.train()
    return out


def autocast(args):
    """bf16 autocast on CUDA: matmuls run in bf16, reductions such as the loss stay in fp32."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda"))


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True  # for matmuls left in fp32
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

    model = build_model(args, tokenizer.vocab_size).to(args.device)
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
        tags=run_tags(args),
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        group=args.wandb_group,
        run_name=args.run_name,
    )
    optimizer = make_optimizer(model, args)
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

        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, args.batch_size, args.block_size, args.device, train_gen)
        with autocast(args):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Returns the total gradient norm before clipping; max_norm=inf only measures it.
        max_norm = args.grad_clip if args.grad_clip > 0 else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        optimizer.step()

        # .item() forces a CPU-GPU sync, so only read values back every log_interval steps.
        if step % args.log_interval == 0:
            logger.log(
                step,
                tokens=(step + 1) * tokens_per_step,
                train_loss=loss.item(),
                grad_norm=grad_norm.item(),
                lr=lr,
                elapsed_s=time.perf_counter() - t0,
            )

    prompt = torch.tensor([tokenizer.encode("\n")], device=args.device)
    model.eval()
    with autocast(args):
        out = generate(model, prompt, max_new_tokens=500, block_size=args.block_size)
    sample = tokenizer.decode(out[0].tolist())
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
