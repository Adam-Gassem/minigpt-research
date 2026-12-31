#!/usr/bin/env bash
# Reward hacking: GRPO from the short SFT model with flawed checkers as the training reward.
# Accuracy is always measured with the exact checker. Extra arguments go to every run.
set -euo pipefail
P="uv run python -m minigpt.posttrain grpo --init runs/post-sft-short/model.pt"
COMMON="--steps ${STEPS:-500} --lr 3e-5 --warmup 10 --eval-problems 2000 --train-problems 100000"
for reward in ${REWARDS:-exact lenient last_digit partial}; do
  $P --reward $reward --run-name hack-$reward${SUFFIX:-} $COMMON "$@"
done
