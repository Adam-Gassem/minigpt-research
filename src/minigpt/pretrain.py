"""Research harness: pretrain a GPT on FineWeb from a config file.

Examples:
    uv run python -m minigpt.pretrain configs/baseline/gpt2.toml
    uv run python -m minigpt.pretrain configs/baseline/gpt2.toml --seed 1 --wandb
    uv run python -m minigpt.pretrain configs/baseline/gpt2.toml --set lr=3e-3 token_budget=2e7

A config file sets any field of TrainConfig; `extends = "other.toml"` inherits from another
file (paths relative to the file), and `--set key=value` overrides on the command line.
Every run trains on the same FineWeb shards and is scored on the same validation tokens,
in bits per byte. Metrics go to runs/<run-name>/metrics.csv, and to wandb with --wandb.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from minigpt import fineweb
from minigpt.hyper import hc_diagnostics
from minigpt.logging_utils import RunLogger, git_info
from minigpt.model import GPT, GPTConfig, generate
from minigpt.moe import MoE, moe_diagnostics
from minigpt.train import autocast, lr_at, make_optimizer


@dataclass
class TrainConfig:
    # model (see GPTConfig); the defaults are GPT-2's components
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    block_size: int = 1024
    vocab_size: int = 50304  # GPT-2's 50257 rounded up to a multiple of 64 for fast matmuls
    dropout: float = 0.0  # every token is seen once, so there is nothing to overfit
    pos: str = "learned"
    norm: str = "layernorm"
    mlp: str = "gelu"
    bias: bool = True
    mlp_hidden: int = 0  # 0 = default width (see GPTConfig)
    moe_experts: int = 8
    moe_top_k: int = 2
    hc: str = "none"  # residual stream: "none", "hc" or "mhc" (see minigpt.hyper)
    hc_streams: int = 4
    hc_dynamic: bool = True
    n_loop: int = 1  # apply the block stack n_loop times with shared weights
    # data
    data_dir: str = "data"
    train_shards: int = 10  # 100M tokens each
    val_tokens: int = 10_485_760  # fixed validation prefix scored at the end of every run
    eval_tokens: int = 1_048_576  # smaller prefix of it, scored during training
    # optimisation
    token_budget: int = 300_000_000  # ~27 min for the baseline on an RTX 4080 SUPER
    batch_size: int = 128  # sequences per optimizer step
    micro_batch_size: int = 16  # sequences per forward pass; the rest is gradient accumulation
    lr: float = 3e-3
    lr_schedule: str = "cosine"
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta2: float = 0.95
    grad_clip: float = 1.0
    compile: bool = True
    # bookkeeping
    seed: int = 0
    eval_interval: int = 250
    log_interval: int = 10
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    run_name: str = ""
    runs_dir: str = "runs"
    wandb: bool = False
    wandb_project: str = "minigpt"
    wandb_group: str = ""
    tags: list[str] = dataclasses.field(default_factory=list)

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.block_size

    @property
    def steps(self) -> int:
        return self.token_budget // self.tokens_per_step

    @property
    def grad_accum(self) -> int:
        if self.batch_size % self.micro_batch_size:
            raise ValueError("batch_size must be a multiple of micro_batch_size")
        return self.batch_size // self.micro_batch_size

    def model_config(self) -> GPTConfig:
        fields = {f.name for f in dataclasses.fields(GPTConfig)}
        return GPTConfig(**{k: v for k, v in dataclasses.asdict(self).items() if k in fields})


def read_toml(path: Path) -> dict:
    """A config file's values, after merging in the files it extends."""
    raw = tomllib.loads(path.read_text())
    parent = raw.pop("extends", None)
    return {**read_toml(path.parent / parent), **raw} if parent else raw


def parse_value(text: str):
    """Read a --set value as TOML (numbers, booleans, lists), else as a plain string."""
    try:
        value = tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text
    # TOML reads 2e7 as a float; let integer fields accept it
    return int(value) if isinstance(value, float) and value.is_integer() else value


def load_config(path: str | Path | None, overrides: list[str] = ()) -> TrainConfig:
    raw = read_toml(Path(path)) if path else {}
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects key=value, got {item!r}")
        raw[key.replace("-", "_")] = parse_value(value)
    known = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg = TrainConfig(**raw)
    if not cfg.run_name:
        cfg.run_name = f"fineweb-{Path(path).stem if path else 'default'}-s{cfg.seed}"
    return cfg


def active_params(model: torch.nn.Module) -> int:
    """Parameters used per token: an MoE layer runs only k of its E experts."""
    n = sum(p.numel() for p in model.parameters())
    for m in model.modules():
        if isinstance(m, MoE):
            n -= m.expert_params() * (m.n_experts - m.top_k) // m.n_experts
    return n


def flops_per_token(model: GPT, cfg: TrainConfig) -> float:
    """Training FLOPs per token: 6 per weight (forward + backward) plus attention scores.

    The weights counted are those used in matmuls: the tied embedding counts once, as the
    output layer; a position-embedding lookup costs nothing. Attention adds 6 FLOPs per
    query-key pair and dimension for q.k and attn.v, forward and backward: 12 * L * C * T,
    halved by the causal mask (PaLM, appendix B, counts it unmasked). Only active
    parameters count (see active_params); routing and hyper-connection mixing are ignored.
    A looped model runs its blocks n_loop times, so their weights count n_loop times.
    """
    n = active_params(model)
    if model.pos_emb is not None:
        n -= model.pos_emb.weight.numel()
    block_params = sum(p.numel() for p in model.blocks.parameters())
    if cfg.mlp == "moe":
        block_params = active_params(model.blocks)
    n += (cfg.n_loop - 1) * block_params
    return 6 * n + 6 * cfg.n_layer * cfg.n_loop * cfg.n_embd * cfg.block_size


@torch.no_grad()
def evaluate(model, windows: torch.Tensor, bytes_per_token: torch.Tensor, cfg) -> dict:
    """Exact loss and bits per byte over fixed validation windows.

    Every window has the same length, so the summed loss is mean loss x number of targets.
    """
    model.eval()
    total_loss, total_tokens, total_bytes = 0.0, 0, 0
    for i in range(0, len(windows), cfg.micro_batch_size):
        batch = windows[i : i + cfg.micro_batch_size]
        x, y = batch[:, :-1].to(cfg.device), batch[:, 1:]
        with autocast(cfg):
            _, loss = model(x, y.to(cfg.device))
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()
        total_bytes += int(bytes_per_token[y].sum())
    model.train()
    return {
        "loss": total_loss / total_tokens,
        "bpb": total_loss / (total_bytes * math.log(2)),
        "bytes_per_token": total_bytes / total_tokens,
    }


def run_tags(cfg: TrainConfig) -> list[str]:
    hc = [] if cfg.hc == "none" else [f"{cfg.hc}{cfg.hc_streams}"]
    if cfg.mlp == "moe":
        hc.append(f"moe{cfg.moe_experts}k{cfg.moe_top_k}")
    shape = [f"L{cfg.n_layer}", f"d{cfg.n_embd}"]
    if cfg.n_loop > 1:
        shape.append(f"loop{cfg.n_loop}")
    return ["fineweb", cfg.pos, cfg.norm, cfg.mlp, *hc, *shape, *cfg.tags]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config", nargs="?", help="TOML config file")
    p.add_argument("--seed", type=int)
    p.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override fields")
    args = p.parse_args()
    overrides = list(args.set)
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    if args.wandb:
        overrides.append("wandb=true")
    cfg = load_config(args.config, overrides)

    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    shard_dir = fineweb.download(cfg.data_dir, cfg.train_shards)
    train_shards = [
        shard_dir / fineweb.shard_name("train", i) for i in range(1, cfg.train_shards + 1)
    ]
    loader = fineweb.TrainLoader(
        train_shards, cfg.micro_batch_size, cfg.block_size, cfg.seed, cfg.device
    )
    val_path = shard_dir / fineweb.shard_name("val", 0)
    val = fineweb.val_windows(val_path, cfg.val_tokens, cfg.block_size)
    val_quick = val[: cfg.eval_tokens // cfg.block_size]
    bytes_per_token = fineweb.token_bytes(cfg.vocab_size)
    needed = cfg.steps * cfg.batch_size
    if needed > loader.windows:
        raise ValueError(
            f"{cfg.steps} steps need {needed} windows; the shards hold {loader.windows}"
        )

    model = GPT(cfg.model_config()).to(cfg.device)
    n_params = sum(p.numel() for p in model.parameters())
    n_embedding = model.tok_emb.weight.numel() + (
        model.pos_emb.weight.numel() if model.pos_emb is not None else 0
    )
    flops = flops_per_token(model, cfg)
    print(
        f"run={cfg.run_name} params={n_params:,} (non-embedding {n_params - n_embedding:,}, "
        f"active {active_params(model):,}) "
        f"steps={cfg.steps} tokens/step={cfg.tokens_per_step:,} grad_accum={cfg.grad_accum} "
        f"GFLOPs/token={flops / 1e9:.3f}"
    )
    train_model = torch.compile(model) if cfg.compile else model

    logger = RunLogger(
        run_dir=Path(cfg.runs_dir) / cfg.run_name,
        fields=[
            "tokens",
            "train_loss",
            "grad_norm",
            "lr",
            "val_loss",
            "val_bpb",
            "tokens_per_s",
            "peak_mem_gb",
            "amax_fwd",
            "amax_bwd",
            "moe_max_load",
            "moe_dropped",
            "elapsed_s",
        ],  # fmt: skip
        config={
            **dataclasses.asdict(cfg),
            "dataset": "fineweb",
            "tokenizer": "gpt2",
            "steps": cfg.steps,
            "grad_accum": cfg.grad_accum,
            "n_params": n_params,
            "n_params_non_embedding": n_params - n_embedding,
            "n_params_active": active_params(model),
            "flops_per_token": flops,
            **git_info(),
        },
        tags=run_tags(cfg),
        use_wandb=cfg.wandb,
        wandb_project=cfg.wandb_project,
        group=cfg.wandb_group or None,
        run_name=cfg.run_name,
    )
    optimizer = make_optimizer(model, cfg)

    cuda = cfg.device.startswith("cuda")
    # In a terminal the bar refreshes every second; redirected to a file, once a minute.
    bar = tqdm(total=cfg.steps, desc=cfg.run_name, unit="step", dynamic_ncols=True,
               mininterval=1 if sys.stderr.isatty() else 60)  # fmt: skip
    postfix = {}
    diagnostics = []  # residual-stream statistics at every eval, saved to diagnostics.json
    diag_idx = val[:4, :-1].to(cfg.device)
    t_start = time.perf_counter()
    for step in range(cfg.steps + 1):
        last = step == cfg.steps
        if step % cfg.eval_interval == 0 or last:
            result = evaluate(train_model, val if last else val_quick, bytes_per_token, cfg)
            with autocast(cfg):
                diag = {**hc_diagnostics(model, diag_idx), **moe_diagnostics(model, diag_idx)}
            diagnostics.append({"step": step, **diag})
            keys = ("amax_fwd", "amax_bwd", "moe_max_load", "moe_dropped")
            gains = {k: diag[k] for k in keys if k in diag}
            logger.log(step, tokens=step * cfg.tokens_per_step, val_loss=result["loss"],
                       val_bpb=result["bpb"], elapsed_s=time.perf_counter() - t_start,
                       **gains)  # fmt: skip
            note = " (full validation set)" if last else ""
            tqdm.write(f"step {step:5d} | val loss {result['loss']:.4f} "
                       f"| val bpb {result['bpb']:.4f}{note}")  # fmt: skip
            postfix["val_bpb"] = f"{result['bpb']:.4f}"
            bar.set_postfix(postfix, refresh=False)
        if last:
            break

        if cuda:
            torch.cuda.synchronize()  # so t0 doesn't include work queued before this step
        t0 = time.perf_counter()
        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum = torch.zeros((), device=cfg.device)
        for _ in range(cfg.grad_accum):
            x, y = loader.next_batch()
            with autocast(cfg):
                _, loss = train_model(x, y)
            # each micro-batch's loss is a mean, so scale to make the summed gradient a mean too
            (loss / cfg.grad_accum).backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip if cfg.grad_clip > 0 else float("inf")
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % cfg.log_interval == 0:
            train_loss = loss_sum.item() / cfg.grad_accum  # .item() waits for the GPU
            dt = time.perf_counter() - t0
            speed = {} if step == 0 else {"tokens_per_s": cfg.tokens_per_step / dt}  # 0 compiles
            logger.log(
                step,
                tokens=(step + 1) * cfg.tokens_per_step,
                train_loss=train_loss,
                grad_norm=grad_norm.item(),
                lr=lr,
                peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
                elapsed_s=time.perf_counter() - t_start,
                **speed,
            )
            postfix.update(loss=f"{train_loss:.4f}", lr=f"{lr:.1e}")
            if speed:
                postfix["tok/s"] = f"{speed['tokens_per_s'] / 1e3:.0f}k"
            bar.set_postfix(postfix, refresh=False)
        bar.update(1)
    bar.close()

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    prompt = torch.tensor([enc.encode("The meaning of life is")], device=cfg.device)
    with autocast(cfg):
        out = generate(model.eval(), prompt, 100, cfg.block_size, temperature=0.8, top_k=50)
    sample = enc.decode(out[0].tolist())
    print("\n--- sample ---\n" + sample)
    (logger.run_dir / "diagnostics.json").write_text(json.dumps(diagnostics))
    torch.save({"model": model.state_dict(), "config": dataclasses.asdict(cfg)},
               logger.run_dir / "model.pt")  # fmt: skip
    logger.summary(
        final_val_loss=result["loss"],
        final_val_bpb=result["bpb"],
        val_bytes_per_token=result["bytes_per_token"],
        wall_time_s=time.perf_counter() - t_start,
        peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
        sample=sample,
    )
    logger.close()
    print(f"\nval bpb {result['bpb']:.4f} | logs: {logger.run_dir}/metrics.csv")


if __name__ == "__main__":
    main()
