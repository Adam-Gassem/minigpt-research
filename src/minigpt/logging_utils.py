"""Run logging: always to CSV (the source of truth for plots), optionally to Weights & Biases."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any


def git_info() -> dict[str, Any]:
    """Commit hash and whether the working tree had uncommitted changes when the run started."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": dirty}


class RunLogger:
    """Writes metrics to `<run_dir>/metrics.csv` and, if enabled, to a wandb run.

    Rows may hold any subset of `fields` (training rows have no val_loss, for example);
    missing values are left empty in the CSV.
    """

    def __init__(
        self,
        run_dir: Path,
        fields: list[str],
        config: dict[str, Any],
        use_wandb: bool = False,
        wandb_project: str = "minigpt",
        run_name: str | None = None,
        tags: list[str] | None = None,
        group: str | None = None,
    ) -> None:
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))

        self._file = open(run_dir / "metrics.csv", "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=["step", *fields])
        self._writer.writeheader()

        self._wandb_run = None
        if use_wandb:
            import wandb  # imported lazily: the CSV path works without a wandb account

            self._wandb_run = wandb.init(
                project=wandb_project,
                name=run_name,
                config=config,
                tags=tags,
                group=group,
                dir=str(run_dir),
            )

    def log(self, step: int, **metrics: float) -> None:
        self._writer.writerow({"step": step, **metrics})
        self._file.flush()  # a crashed run still leaves a usable CSV
        if self._wandb_run is not None:
            self._wandb_run.log(metrics, step=step)

    def summary(self, **values: Any) -> None:
        """Final values (e.g. a text sample) that belong to the run, not to a step."""
        (self.run_dir / "summary.json").write_text(json.dumps(values, indent=2))
        if self._wandb_run is not None:
            self._wandb_run.summary.update(values)

    def close(self) -> None:
        self._file.close()
        if self._wandb_run is not None:
            self._wandb_run.finish()
