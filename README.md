# minigpt-research

A GPT written from scratch in PyTorch, and a controlled study of recent architectural
techniques at 30–100M parameters: hyper-connections and manifold-constrained
hyper-connections, mixture of experts, looped transformers and a byte-level H-Net, plus
post-training with SFT, DPO and GRPO, and a study of reward hacking in GRPO. Every model is trained on the same FineWeb text and
scored on the same validation set in **bits per byte**, so models with different
tokenizers compare directly.

The write-up is a series of articles in [`docs/`](docs/index.html) (open `docs/index.html`
locally), with the theory behind each technique and every figure drawn from the logged
runs.

## Results

All FineWeb runs: 300M tokens of text (1.33B bytes), one seed, AdamW with lr 3e-3 and a
cosine schedule, on one RTX 4080 SUPER. Validation: the bytes of the first 10.5M tokens of
the FineWeb validation shard (46.5M bytes). Lower bits per byte is better.

**The modern baseline** (8 blocks, width 512, 51M parameters). Each row adds one change
to GPT-2's components:

| Model | Val bpb | Δ |
|---|---|---|
| GPT-2 components | 1.2973 | |
| + RoPE | 1.2729 | −0.0244 |
| + RMSNorm | 1.2746 | +0.0017 |
| + SwiGLU (the baseline) | **1.2683** | −0.0063 |

**Techniques**, each compared with the baseline under a stated matching rule:

| Technique | Model | Val bpb | vs baseline | Tokens/s | Matched on |
|---|---|---|---|---|---|
| Hyper-connections | HC, 4 streams | 1.2444 | −0.024 | 106k | tokens, ≈params |
| | mHC, 4 streams | 1.2566 | −0.012 | 115k | tokens, ≈params |
| | baseline, same wall-clock as HC | 1.2164 | −0.052 | 192k | time |
| Depth (24 blocks, width 256) | standard / HC / mHC | 1.2949 / 1.2544 / 1.2690 | — / −0.041 / −0.026 | 207k / 103k / 95k | tokens, ≈params |
| Mixture of experts | 8 experts, top-2 | 1.2490 | −0.019 | 160k | FLOPs per token |
| | dense, same total params | 1.2491 | −0.019 | 108k | parameters (1.9× FLOPs) |
| Looped transformer | 4 blocks × 2 | 1.2918 | +0.024 | 193k | FLOPs per token |
| | 4 blocks × 4 / 16 blocks | 1.2835 / 1.2415 | +0.015 / −0.027 | 125k / 123k | FLOPs (vs each other) |
| H-Net (bytes, learned chunks) | 1 stage, 14 main blocks | 1.5447 | +0.276 | 245k bytes/s (baseline 850k) | FLOPs per byte, ≈params |
| | 1 stage, 8 main blocks | 1.5640 | +0.296 | 278k bytes/s | main network = baseline (74% FLOPs) |
| | 14 main blocks, chunks fixed at word starts | 1.4959 | +0.228 | 251k bytes/s | same model, no router |

What we found:
- **HC** improves the baseline at a fixed token budget, and more at 24 blocks, even though
  its composite residual gain reaches 44 (8 blocks) and 471 (24 blocks). **mHC** keeps
  the gain near 1 as promised but gets half to two thirds of HC's improvement. In plain
  PyTorch neither pays for its 2× slowdown: given HC's wall-clock time, the baseline wins.
- **MoE** matches a dense model with its full 103M parameters at half the FLOPs per token
  and 48% higher throughput; the router stays balanced.
- **Looping** a block buys only 23–27% of what the same compute spent on distinct blocks
  buys: at this scale the loss follows parameters, not compute.
- **Post-training** on 3-digit addition: from a 76.4% SFT model, more SFT reaches 97.9%,
  GRPO 88.4% with no labels, and plain DPO on self-generated pairs *drops* to 44% or less
  (likelihood displacement); an NLL term on the chosen answer gives 78.8%.
- **Reward hacking**: GRPO trained against a checker that passes unreadable answers finds
  the hole in ~10 steps (both seeds): malformed samples go from under 20% to over 95% between
  steps 20 and 30, and sampled accuracy falls to 1% while the reward reaches 0.99. A
  checker that reads only the last digit makes that digit perfect while the others decay;
  without the KL penalty they fall to chance (76% → 2% accuracy, against 89% for the same
  run with the exact checker). KL β = 1 prevents the first hack; β = 0.2 only changes its
  form. A partial-credit checker is not hacked. Greedy decoding hides the hack (62% vs 1%
  sampled).
- **H-Net** learns its target compression (5.9 bytes per chunk) within 250 steps, but
  trails BPE by 0.28 bits per byte at matched FLOPs, a gap that stays flat for the last two
  thirds of training. Its boundaries are not words: a byte inside a word is as likely to
  start a chunk as one after a space; only punctuation stands out. With the router
  replaced by a chunk at every word, the gap shrinks only to 0.23: most of the cost is in
  reading bytes, not in learning the segmentation. The paper needs ~100B bytes for H-Net
  to overtake BPE; we trained on 1.3B.
- Zero-shot HellaSwag is at chance (25–26%) for every model: at this scale only the
  validation loss separates them.

## Reproduce

```bash
uv sync                                               # Python 3.12, torch with CUDA
uv run python -m minigpt.fineweb                       # FineWeb GPT-2 shards (~2 GB)
uv run python -m minigpt.pretrain configs/baseline/swiglu.toml   # one run, ~27 min
bash scripts/baseline_ablation.sh                      # the four baseline rows
bash scripts/lr_sweep.sh                               # the 100M-token learning-rate sweep
uv run python -m minigpt.pretrain configs/hc/hc.toml   # any config in configs/
uv run python -m minigpt.bytes_data                     # byte view of the shards, for H-Net
bash scripts/posttrain.sh                              # SFT / DPO / GRPO, ~5 min
bash scripts/reward_hacking.sh                         # GRPO with flawed checkers, ~6 min
uv run python -m minigpt.hellaswag runs/fineweb-swiglu-s0
bash scripts/figures.sh                                # regenerate docs/data/*.json
uv run pytest                                          # 100+ tests, CPU, seconds
```

Each run writes `runs/<name>/metrics.csv`, `summary.json` and a checkpoint; add `--wandb`
to also log to Weights & Biases, and `--set key=value` to override any config field.

## Code

| Module | What it holds |
|---|---|
| `model.py` | the GPT: attention, RoPE, RMSNorm, SwiGLU, and the hooks for HC, MoE and looping |
| `hyper.py` | hyper-connections, mHC (log-domain Sinkhorn) and the Amax diagnostics |
| `moe.py` | top-k mixture of experts with capacity, balance and z-losses |
| `mamba.py`, `hnet.py` | Mamba-2 in plain PyTorch (chunked SSD scan) and the 1-stage H-Net |
| `fineweb.py`, `bytes_data.py` | token shards, exact bytes per token, the byte-level view |
| `pretrain.py` | the research harness: configs, training loop, evaluation, logging |
| `posttrain.py` | SFT, DPO (with optional NLL term) and GRPO on 3-digit addition, with flawed checkers |
| `*_report.py`, `export_site.py` | the data behind the website's figures |

## Limits

One seed per configuration; differences below ~0.01 bits per byte are within the noise we
would expect. One scale (30–100M parameters, 300M tokens). Throughput numbers come from
plain PyTorch without fused kernels, which penalises hyper-connections and H-Net in
particular.
