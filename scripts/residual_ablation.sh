#!/usr/bin/env bash
# The residual-connection ablation: the same GPT with and without skip connections,
# at 1, 2 and 6 blocks, 2,000 steps each (about 2.5 minutes in total on an RTX 4080 SUPER).
#
#   bash scripts/residual_ablation.sh            # CSV logs in runs/ only
#   bash scripts/residual_ablation.sh --wandb    # also stream to wandb, grouped as "residual-ablation"
#
# Extra arguments are passed to every run (for example --seed 1).
set -euo pipefail
cd "$(dirname "$0")/.."

for layers in 1 2 6; do
  name="shakespeare-gpt-2k-L${layers}"
  [ "$layers" = 6 ] && name="shakespeare-gpt-2k"  # the 6-block run is the Part 2 baseline
  for variant in res nores; do
    flags=()
    suffix=""
    if [ "$variant" = nores ]; then
      flags=(--no-residual)
      suffix="-nores"
    fi
    uv run python -m minigpt.train --model gpt --steps 2000 --eval-interval 250 \
      --n-layer "$layers" "${flags[@]}" --run-name "${name}${suffix}-s0" \
      --wandb-group residual-ablation "$@"
  done
done
