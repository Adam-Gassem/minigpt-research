#!/usr/bin/env bash
# The four rows of the modern-baseline ablation (GPT-2 -> +RoPE -> +RMSNorm -> +SwiGLU),
# one seed each (~27 min per row on an RTX 4080 SUPER). Another seed: SEED=1 bash ...
# Extra arguments go to every run, e.g. `bash scripts/baseline_ablation.sh --wandb`.
set -euo pipefail
SEED="${SEED:-0}"
for config in gpt2 rope rmsnorm swiglu; do
  uv run python -m minigpt.pretrain "configs/baseline/${config}.toml" --seed "$SEED" "$@"
done
