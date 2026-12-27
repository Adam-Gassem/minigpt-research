"""Data for the website's Part 3 (FineWeb, the modern baseline, the learning rate).

Everything here runs on the CPU: the validation-set statistics, a tokenized example, the
parameter and FLOP counts of the four baseline models, the learning-rate schedule, and the
logs of finished FineWeb runs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from minigpt import fineweb
from minigpt.model import GPT
from minigpt.pretrain import TrainConfig, flops_per_token, load_config
from minigpt.train import lr_at

BASELINE_ROWS = ("gpt2", "rope", "rmsnorm", "swiglu")
EXAMPLE_DOC = 3  # index of the validation document shown tokenized (a short blog post)


def validation_stats(cfg: TrainConfig) -> dict:
    path = Path(cfg.data_dir) / "fineweb10B" / fineweb.shard_name("val", 0)
    windows = fineweb.val_windows(path, cfg.val_tokens, cfg.block_size)
    targets = windows[:, 1:].reshape(-1).numpy()
    tb = fineweb.token_bytes().numpy()
    stream = windows.reshape(-1).numpy()
    eot = np.flatnonzero(stream == fineweb.EOT)
    doc_len = np.diff(eot)
    byte_hist = np.bincount(tb[targets])
    edges = [2**i for i in range(0, 16)]
    doc_hist = np.histogram(doc_len, bins=edges)[0]
    return {
        "tokens": int(targets.size),
        "bytes": int(tb[targets].sum()),
        "bytes_per_token": float(tb[targets].sum() / targets.size),
        "documents": int(len(eot)),
        "doc_len_median": float(np.median(doc_len)),
        "doc_len_mean": float(doc_len.mean()),
        "doc_frac_longer_than_block": float((doc_len > cfg.block_size).mean()),
        "doc_hist": {"edges": edges, "counts": doc_hist.tolist()},
        "token_bytes_hist": byte_hist.tolist(),
        "eot_fraction": float((targets == fineweb.EOT).mean()),
    }


def tokenized_example(cfg: TrainConfig, n_tokens: int = 80) -> list[dict]:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    path = Path(cfg.data_dir) / "fineweb10B" / fineweb.shard_name("val", 0)
    stream = np.asarray(fineweb.load_shard(path)[:200_000], dtype=np.int64)
    eot = np.flatnonzero(stream == fineweb.EOT)
    ids = stream[eot[EXAMPLE_DOC] + 1 : eot[EXAMPLE_DOC + 1]][:n_tokens].tolist()
    # Byte-level BPE can split one multi-byte character across tokens; such tokens don't
    # decode alone, so each token records its bytes and the group of tokens it shares a
    # character with.
    out, pending = [], []
    for i in ids:
        raw = enc.decode_single_token_bytes(i)
        pending.append((i, raw))
        joined = b"".join(r for _, r in pending)
        try:
            text = joined.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for tid, r in pending:
            out.append(
                {
                    "id": tid,
                    "hex": r.hex(" "),
                    "bytes": len(r),
                    "text": text if len(pending) == 1 else "",
                    "shared": text if len(pending) > 1 else "",
                }
            )
        pending = []
    return out


def param_breakdown(cfg: TrainConfig) -> dict:
    with torch.device("meta"):  # shapes only: no memory, no initialisation
        model = GPT(cfg.model_config())
    n = lambda m: sum(p.numel() for p in m.parameters()) if m is not None else 0  # noqa: E731
    blk = model.blocks[0]
    total = n(model)
    emb = n(model.tok_emb) + n(model.pos_emb)
    C, L, T = cfg.n_embd, cfg.n_layer, cfg.block_size
    return {
        "total": total,
        "non_embedding": total - emb,
        "tok_emb": n(model.tok_emb),
        "pos_emb": n(model.pos_emb),
        "attn": n(blk.attn) * L,
        "mlp": n(blk.mlp) * L,
        "norms": (n(blk.ln1) + n(blk.ln2)) * L + n(model.ln_f),
        "mlp_hidden": getattr(blk.mlp, "hidden", 4 * C),
        "flops_per_token": flops_per_token(model, cfg),
        # DeepSeek LLM's non-embedding FLOPs per token, M = 72 L C^2 + 12 L C T
        "deepseek_M": 72 * L * C**2 + 12 * L * C * T,
    }


def run_log(run_dir: Path) -> dict | None:
    """Eval curve, throughput and final numbers of one FineWeb run, or None if unfinished."""
    if not (run_dir / "summary.json").exists():
        return None
    config = json.loads((run_dir / "config.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    import csv

    rows = list(csv.DictReader(open(run_dir / "metrics.csv")))
    ev = [r for r in rows if r["val_bpb"]]
    tr = [r for r in rows if r["train_loss"]]
    speed = sorted(float(r["tokens_per_s"]) for r in tr if r["tokens_per_s"])
    return {
        "name": run_dir.name,
        "lr": config["lr"],
        "token_budget": config["token_budget"],
        "pos": config["pos"],
        "norm": config["norm"],
        "mlp": config["mlp"],
        "steps": config["steps"],
        "final_bpb": summary["final_val_bpb"],
        "final_loss": summary["final_val_loss"],
        "wall_time_s": summary["wall_time_s"],
        "peak_mem_gb": summary["peak_mem_gb"],
        "tokens_per_s": speed[len(speed) // 2] if speed else None,
        "eval": {
            "tokens": [int(r["tokens"]) for r in ev],
            "bpb": [round(float(r["val_bpb"]), 4) for r in ev],
        },
        "train": {  # every 5th logged step is enough for a plot
            "tokens": [int(r["tokens"]) for r in tr[::5]],
            "loss": [round(float(r["train_loss"]), 4) for r in tr[::5]],
        },
        "sample": summary.get("sample", ""),
        # fields of the later techniques; runs from before they existed get the defaults
        "n_layer": config["n_layer"],
        "n_loop": config.get("n_loop", 1),
        "hc": config.get("hc", "none"),
        "mlp_hidden": config.get("mlp_hidden", 0),
        "moe_experts": config.get("moe_experts", 8),
        "moe_top_k": config.get("moe_top_k", 2),
        "n_params": config["n_params"],
        "n_params_active": config.get("n_params_active", config["n_params"]),
        # H-Net's FLOPs depend on the learned compression, known only at the end
        "flops_per_token": summary.get("flops_per_token", config["flops_per_token"]),
        "arch": config.get("arch", "gpt"),  # "hnet": tokens, budget and FLOPs count bytes
        "bytes_per_chunk": summary.get("bytes_per_chunk"),
        "outer_lr_mult": config.get("outer_lr_mult"),
        "grad_norm": {  # every 5th logged step
            "tokens": [int(r["tokens"]) for r in tr[::5]],
            "value": [round(float(r["grad_norm"]), 4) for r in tr[::5]],
        },
    }


def is_baseline_run(run: dict) -> bool:
    """A run of the four baseline rows (or their sweeps), not of a later technique.

    Only the 100M-token sweep and 300M-token rows belong to Part 3; a baseline trained for
    another budget (the wall-clock comparison of Part 4) does not.
    """
    return (
        run["arch"] == "gpt"
        and run["token_budget"] in (100_000_000, 300_000_000)
        and run["hc"] == "none"
        and run["n_loop"] == 1
        and run["mlp"] in ("gelu", "swiglu")
        and run["mlp_hidden"] == 0
        and run["n_layer"] == 8
    )


def pretraining_report(runs_dir: str | Path = "runs", configs: str | Path = "configs") -> dict:
    rows = {
        name: load_config(Path(configs) / "baseline" / f"{name}.toml") for name in BASELINE_ROWS
    }
    cfg = rows["gpt2"]
    schedule_steps = list(range(0, cfg.steps, max(1, cfg.steps // 400))) + [cfg.steps - 1]
    runs = [run_log(d) for d in sorted(Path(runs_dir).glob("fineweb-*")) if d.is_dir()]
    return {
        "config": {
            k: getattr(cfg, k)
            for k in (
                "n_layer",
                "n_head",
                "n_embd",
                "block_size",
                "vocab_size",
                "token_budget",
                "batch_size",
                "micro_batch_size",
                "lr",
                "warmup_steps",
                "weight_decay",
                "beta2",
                "grad_clip",
                "val_tokens",
                "eval_tokens",
                "train_shards",
            )
        }  # fmt: skip
        | {
            "steps": cfg.steps,
            "tokens_per_step": cfg.tokens_per_step,
            "grad_accum": cfg.grad_accum,
        },
        "rows": {
            name: {"pos": c.pos, "norm": c.norm, "mlp": c.mlp, "params": param_breakdown(c)}
            for name, c in rows.items()
        },
        "schedule": {
            "step": schedule_steps,
            "lr_over_peak": [round(lr_at(s, cfg) / cfg.lr, 5) for s in schedule_steps],
        },
        "val": validation_stats(cfg),
        "example": tokenized_example(cfg),
        "runs": [r for r in runs if r is not None and is_baseline_run(r)],
        "ln_vocab": math.log(cfg.vocab_size),
    }


if __name__ == "__main__":
    out = Path("docs/data/pretraining.json")
    report = pretraining_report()
    out.write_text(json.dumps(report, separators=(",", ":")))
    print(f"wrote {out}: {len(report['runs'])} finished FineWeb runs, "
          f"{report['val']['bytes_per_token']:.3f} bytes/token")  # fmt: skip
