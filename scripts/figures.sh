#!/usr/bin/env bash
# Regenerate every data file the website's figures read (docs/data/*.json) from the run
# logs in runs/. Runs on the CPU; the checkpoints needed for Parts 1-2 are loaded from runs/.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=
# Parts 1-2: Tiny Shakespeare runs, the bigram and transformer analyses
uv run python -m minigpt.export_site --only shakespeare-bigram-s0 shakespeare-gpt-s0 \
  shakespeare-gpt-2k-s0 shakespeare-gpt-2k-s1 \
  shakespeare-gpt-2k-{L1,L2}-s{0,1} shakespeare-gpt-2k-{L1-,L2-,}nores-s{0,1}
# Part 3: FineWeb, the baseline ablation and the learning-rate sweep
uv run python -m minigpt.pretraining_report
# Parts 4-8: every finished FineWeb run with its diagnostics, and the post-training runs
uv run python -m minigpt.techniques_report
