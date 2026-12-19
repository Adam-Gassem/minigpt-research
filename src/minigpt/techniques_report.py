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
    out = {
        "step": [e["step"] for e in evals],
        "block_rms": [[round(v, 4) for v in e["block_rms"]] for e in evals],
    }
    for key in ("amax_fwd", "amax_bwd", "moe_max_load", "moe_dropped"):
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
        runs.append(log)
    return {"baseline": BASELINE, "runs": runs}


if __name__ == "__main__":
    out = Path("docs/data/techniques.json")
    report = techniques_report()
    out.write_text(json.dumps(report, separators=(",", ":")))
    print(f"wrote {out}: {len(report['runs'])} finished runs")
