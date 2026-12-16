"""Export training logs and model analyses to docs/data/ for the project website.

Usage:
    uv run python -m minigpt.export_site                 # every run in runs/
    uv run python -m minigpt.export_site --only shakespeare-bigram-s0 shakespeare-gpt-s0 \
        shakespeare-gpt-2k-s0

The website reads only this JSON file, so the published results are exactly the runs
exported here (runs/ itself stays out of git).
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

from minigpt.analysis import shakespeare_report
from minigpt.gpt_analysis import gpt_report, overfit_report, residual_study


# Runs of the residual-connection ablation, by depth and with or without skip connections.
def _ablation_run(depth: int, residual: bool, seed: int) -> str:
    layers = "" if depth == 6 else f"-L{depth}"  # the 6-block run is the Part 2 baseline
    return f"shakespeare-gpt-2k{layers}{'' if residual else '-nores'}-s{seed}"


RESIDUAL_RUNS = {
    f"{depth}-{'res' if res else 'nores'}": [_ablation_run(depth, res, seed) for seed in (0, 1)]
    for depth in (1, 2, 6)
    for res in (True, False)
}

# Config keys worth showing on the site; everything else (paths, device) stays private.
PUBLIC_CONFIG = [
    "study",
    "dataset",
    "model",
    "tokenizer",
    "vocab_size",
    "n_params",
    "steps",
    "batch_size",
    "block_size",
    "lr",
    "lr_schedule",
    "warmup_steps",
    "weight_decay",
    "beta2",
    "grad_clip",
    "n_layer",
    "n_head",
    "n_embd",
    "dropout",
    "residual",
    "seed",
    "n_train_tokens",
    "git_commit",
    "git_dirty",
]
MAX_TRAIN_POINTS = 300  # downsample per-step training curves to keep the file small


def _num(value: str) -> float | None:
    return round(float(value), 5) if value not in ("", None) else None


def load_run(run_dir: Path) -> dict | None:
    metrics_path, config_path = run_dir / "metrics.csv", run_dir / "config.json"
    if not (metrics_path.exists() and config_path.exists()):
        return None
    config = json.loads(config_path.read_text())
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    with open(metrics_path, newline="") as f:
        rows = list(csv.DictReader(f))
    evals = [r for r in rows if r.get("val_loss")]
    trains = [r for r in rows if r.get("train_loss")]
    stride = max(1, len(trains) // MAX_TRAIN_POINTS)
    trains = trains[::stride]

    def column(rs: list[dict], key: str) -> list[float | None]:
        return [_num(r.get(key, "")) for r in rs]

    return {
        "name": run_dir.name,
        "config": {k: config[k] for k in PUBLIC_CONFIG if k in config},
        "final": {
            "val_loss": _num(evals[-1]["val_loss"]) if evals else None,
            "val_bpb": _num(evals[-1].get("val_bpb", "")) if evals else None,
            "elapsed_s": _num(rows[-1]["elapsed_s"]) if rows else None,
        },
        "eval": {k: column(evals, k) for k in ["step", "tokens", "val_loss", "val_bpb"]},
        "train": {k: column(trains, k) for k in ["step", "tokens", "train_loss", "grad_norm"]},
        "sample": summary.get("sample"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="docs/data/runs.json")
    p.add_argument("--only", nargs="*", help="run names to export (default: all)")
    p.add_argument(
        "--bigram-run", default="shakespeare-bigram-s0", help="run whose learned table is shown"
    )
    p.add_argument("--gpt-run", default="shakespeare-gpt-2k-s0", help="GPT analysed in Part 2")
    p.add_argument(
        "--overfit-run", default="shakespeare-gpt-s0", help="longer GPT run that overfits"
    )
    args = p.parse_args()

    run_dirs = sorted(d for d in Path(args.runs_dir).iterdir() if d.is_dir())
    if args.only:
        # the residual ablation's runs are always exported: the Part 2 figures need them
        keep = set(args.only) | {name for names in RESIDUAL_RUNS.values() for name in names}
        run_dirs = [d for d in run_dirs if d.name in keep]
    runs = [r for r in map(load_run, run_dirs) if r is not None]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"exported": date.today().isoformat(), "runs": runs}, indent=1))
    print(f"exported {len(runs)} run(s) to {out}: {', '.join(r['name'] for r in runs)}")

    report = shakespeare_report(Path(args.runs_dir) / args.bigram_run / "model.pt")
    report_path = out.parent / "shakespeare.json"
    report_path.write_text(json.dumps(report, separators=(",", ":")))
    learned = report["learned"]
    print(
        f"wrote {report_path}: baselines {report['baselines']}"
        + (f", learned val {learned['val_loss']:.4f}" if learned else ", no checkpoint found")
    )

    gpt_ckpt = Path(args.runs_dir) / args.gpt_run / "model.pt"
    if gpt_ckpt.exists():
        gpt = gpt_report(gpt_ckpt)
        gpt["run"] = args.gpt_run
        overfit_ckpt = Path(args.runs_dir) / args.overfit_run / "model.pt"
        if overfit_ckpt.exists():
            gpt["overfit"] = {"run": args.overfit_run, **overfit_report(overfit_ckpt)}
        gpt["residual_study"] = residual_study(RESIDUAL_RUNS, Path(args.runs_dir))
        gpt_path = out.parent / "transformer.json"
        gpt_path.write_text(json.dumps(gpt, separators=(",", ":")))
        print(f"wrote {gpt_path}: full-split loss {gpt['loss']}")


if __name__ == "__main__":
    main()
