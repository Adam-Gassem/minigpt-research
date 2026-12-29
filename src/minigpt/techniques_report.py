"""Data for the website's technique pages (hyper-connections, mixture of experts, looping).

Collects every finished FineWeb run with its config, eval curve and residual-stream /
expert diagnostics, plus the modern baseline row they are all compared against. Runs on
the CPU and reads only the run directories.

    uv run python -m minigpt.techniques_report
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from minigpt import fineweb
from minigpt.hyper import hc_diagnostics
from minigpt.model import GPT
from minigpt.pretrain import TrainConfig
from minigpt.pretraining_report import run_log

BASELINE = "fineweb-swiglu-s0"


def diagnostics(run_dir: Path) -> dict | None:
    """Residual gain, per-block RMS and expert load at every eval, if the run logged them."""
    path = run_dir / "diagnostics.json"
    if not path.exists():
        return None
    evals = json.loads(path.read_text())
    out = {"step": [e["step"] for e in evals]}
    if "block_rms" in evals[-1]:
        out["block_rms"] = [[round(v, 4) for v in e["block_rms"]] for e in evals]
    if "chunks" in evals[-1]:  # H-Net: the learned chunking of a fixed passage at every eval
        out["chunks"] = [e["chunks"] for e in evals]
    for key in ("amax_fwd", "amax_bwd", "moe_max_load", "moe_dropped", "bytes_per_chunk"):
        if key in evals[-1]:
            out[key] = [round(e[key], 5) for e in evals]
    last = evals[-1]
    if "res_mean" in last:  # mean mixing matrix of every sublayer, at the end of training
        out["res_mean"] = [[[round(v, 4) for v in row] for row in m] for m in last["res_mean"]]
        out["res_mean_first_eval"] = [
            [[round(v, 4) for v in row] for row in m] for m in evals[1]["res_mean"]
        ] if len(evals) > 1 else None  # fmt: skip
    if "moe_load" in last:
        out["moe_load"] = [[round(v, 4) for v in layer] for layer in last["moe_load"]]
    return out


def checkpoint_diagnostics(run_dir: Path) -> dict | None:
    """Final-checkpoint diagnostics for runs from before diagnostics.json existed (CPU)."""
    ckpt_path = run_dir / "model.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    known = TrainConfig.__dataclass_fields__
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items() if k in known})
    model = GPT(cfg.model_config())
    model.load_state_dict(ckpt["model"])
    val = Path(cfg.data_dir) / "fineweb10B" / fineweb.shard_name("val", 0)
    idx = fineweb.val_windows(val, 4 * cfg.block_size * 2, cfg.block_size)[:4, :-1]
    d = hc_diagnostics(model, idx)  # same 4 windows the harness uses
    return {"step": [cfg.steps], "block_rms": [[round(v, 4) for v in d["block_rms"]]]}


def hnet_boundaries(run_dir: Path, n_windows: int = 24) -> dict | None:
    """Where a trained H-Net's boundaries fall, on random validation windows (CPU)."""
    from minigpt import bytes_data
    from minigpt.hnet import HNet, boundary_classes, route

    ckpt_path = run_dir / "model.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    known = TrainConfig.__dataclass_fields__
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items() if k in known})
    model = HNet(cfg.hnet_config())
    model.load_state_dict(ckpt["model"])
    model.eval()
    val = bytes_data.val_windows(cfg.data_dir, cfg.val_tokens, cfg.block_size)
    idx = val[torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[:n_windows], :-1]
    b = torch.cat([model.boundaries(idx[i : i + 4]) for i in range(0, n_windows, 4)])
    # boundary probabilities on one short passage, for the architecture figure
    text = "The researchers found that the model learned to split words into chunks."
    ex = torch.tensor([list(text.encode())])
    with torch.no_grad():
        x = model.encoder(model.embed(ex))
        p, _ = route(x, model.w_q, model.w_k)
    return {"bytes_per_chunk": b.numel() / b.sum().item(), "classes": boundary_classes(idx, b),
            "example": {"text": text, "p": [round(v, 3) for v in p[0].tolist()]}}  # fmt: skip


def posttrain_log(run_dir: Path) -> dict | None:
    """Accuracy curves and training signals of one post-training run, or None if unfinished."""
    if not (run_dir / "summary.json").exists():
        return None
    import csv

    config = json.loads((run_dir / "config.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    rows = list(csv.DictReader(open(run_dir / "metrics.csv")))
    ev = [r for r in rows if r["eval_acc"]]
    tr = [r for r in rows if r["loss"]]
    col = lambda rs, k: [round(float(r[k]), 5) if r[k] else None for r in rs]  # noqa: E731
    return {
        "name": run_dir.name,
        "mode": config["mode"],
        "init": config["init"],
        "lr": config["lr"],
        "steps": config["steps"],
        "batch_size": config["batch_size"],
        "group": config.get("group"),
        "beta": config.get("beta"),
        "dpo_nll": config.get("dpo_nll", 0.0),
        "kl_beta": config.get("kl_beta"),
        "dpo_pairs": config.get("dpo_pairs"),
        "dpo_sample_accuracy": config.get("dpo_sample_accuracy"),
        "final_eval_acc": summary["final_eval_acc"],
        "final_eval_acc_t1": summary["final_eval_acc_t1"],
        "wall_time_s": summary["wall_time_s"],
        "examples": summary["examples"],
        "eval": {
            "step": [int(r["step"]) for r in ev],
            "acc": col(ev, "eval_acc"),
            "acc_t1": col(ev, "eval_acc_t1"),
        },  # fmt: skip
        "train": {
            "step": [int(r["step"]) for r in tr],
            "loss": col(tr, "loss"),
            "reward": col(tr, "train_reward"),
            "kl": col(tr, "kl"),
            "margin": col(tr, "margin"),
            "chosen_shift": col(tr, "chosen_shift") if "chosen_shift" in tr[0] else None,
            "rejected_shift": col(tr, "rejected_shift") if "rejected_shift" in tr[0] else None,
        },  # fmt: skip
    }


def techniques_report(runs_dir: str | Path = "runs") -> dict:
    runs = []
    for d in sorted(Path(runs_dir).glob("fineweb-*")):
        log = run_log(d) if d.is_dir() else None
        if log is None:
            continue
        log["diagnostics"] = diagnostics(d)
        if log["diagnostics"] is None and d.name == BASELINE:
            log["diagnostics"] = checkpoint_diagnostics(d)
        log["wandb_group"] = json.loads((d / "config.json").read_text()).get("wandb_group", "")
        if d.name == "fineweb-hnet-s0":
            log["boundaries"] = hnet_boundaries(d)
        runs.append(log)
    post = [posttrain_log(d) for d in sorted(Path(runs_dir).glob("post-*")) if d.is_dir()]
    return {"baseline": BASELINE, "runs": runs, "posttrain": [p for p in post if p]}


if __name__ == "__main__":
    out = Path("docs/data/techniques.json")
    report = techniques_report()
    out.write_text(json.dumps(report, separators=(",", ":")))
    print(f"wrote {out}: {len(report['runs'])} finished runs")
