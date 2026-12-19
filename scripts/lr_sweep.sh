#!/usr/bin/env bash
# Learning-rate sweep on the first and last rows of the baseline ablation, at a reduced
# budget of 100M tokens (~10 min per run on an RTX 4080 SUPER). Extra arguments go to
# every run, e.g. `bash scripts/lr_sweep.sh --wandb`. Override the grid with LRS, e.g.
# `LRS="8e-3" bash scripts/lr_sweep.sh --wandb` to extend it when the best rate is at an edge.
set -euo pipefail
LRS=${LRS:-"1e-3 2e-3 4e-3"}
for config in gpt2 swiglu; do
  for lr in $LRS; do
    uv run python -m minigpt.pretrain "configs/baseline/${config}.toml" "$@" --set \
      lr="$lr" token_budget=1e8 wandb_group=lr-sweep \
      run_name="fineweb-${config}-lr${lr}-100M-s0"
  done
done
