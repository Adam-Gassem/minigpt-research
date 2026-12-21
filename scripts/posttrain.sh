#!/usr/bin/env bash
# Post-training study on 3-digit addition, starting from the modern baseline (Part 3).
# A short SFT gives a partly trained starting point; from it, three ways to spend more
# training: more labelled SFT, DPO on self-generated preference pairs, and GRPO with an
# exact-match reward. A long SFT with plenty of labels is the ceiling. Extra arguments go to
# every run, e.g. `bash scripts/posttrain.sh --wandb`. DPO runs ~3 epochs over its pairs.
set -euo pipefail
P="uv run python -m minigpt.posttrain"
COMMON="--eval-problems 2000 --train-problems 100000 $*"
$P sft --steps 300 --batch-size 128 --lr 3e-4 --run-name post-sft-short $COMMON
$P sft --init runs/post-sft-short/model.pt --steps 500 --batch-size 128 --lr 1e-4 --seed 1 \
  --run-name post-sft-more $COMMON
$P sft --steps 1500 --batch-size 128 --lr 1e-3 --run-name post-sft-long $COMMON
for lr in 1e-5 3e-5; do
  $P dpo --init runs/post-sft-short/model.pt --steps 150 --lr $lr --warmup 10 \
    --run-name post-dpo-lr$lr $COMMON
  $P grpo --init runs/post-sft-short/model.pt --steps 500 --lr $lr --warmup 10 \
    --run-name post-grpo-lr$lr $COMMON
done
