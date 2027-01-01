# minigpt-research

A GPT written from scratch in PyTorch, and a controlled study of recent architectural
techniques at 30–100M parameters: hyper-connections and manifold-constrained
hyper-connections, mixture of experts, looped transformers and a byte-level H-Net, plus
post-training with SFT, DPO and GRPO, and a study of reward hacking in GRPO. Every model is trained on the same FineWeb text and
scored on the same validation set in **bits per byte**, so models with different
tokenizers compare directly.

**[Download model weights on Hugging Face](https://huggingface.co/Adam-ousse/minigpt-research)** · [Figures by part](#figures-by-part) · [References](#references)

To explore the interactive figures, run `python -m http.server 8000 --directory docs`
from the repository root and open [the first article](http://localhost:8000/).

## Figures by part

| [Part 1 · A bigram language model](docs/index.html) | [Part 2 · Attention and the transformer](docs/transformer.html) |
|---|---|
| ![65 × 65 matrix of next-character probabilities with the q row outlined](docs/figures/index.png) | ![36 attention maps with strong near-diagonal bands in the first layer](docs/figures/transformer.png) |
| Each row gives the current character and each column a possible next character. Darker cells mean higher probability. In the outlined row, **q → u** has a probability of 99.1%. | Each row shows a layer and each column a head. The bands just below the diagonal show attention to the previous character. In layer 1, heads 3 and 5 put **95% and 96%** of their attention there on average. |

The bigram model uses `q` to predict `u`. The transformer can go a step further.
When it reads the `u`, those early heads can bring information about the preceding
`q` into the same position. Later layers can then use the pair `qu` alongside
the wider context to predict what comes next.

### [Part 3 · Pretraining on FineWeb](docs/pretraining.html)

RoPE accounts for most of the improvement over the GPT-2 components. Adding RMSNorm and
SwiGLU brings the final loss to 1.2683 bits per byte. Values below zero in the plot
indicate lower loss than the GPT-2 run.

![Validation loss relative to GPT-2 components as training progresses.](docs/figures/pretraining.png)

### [Part 4 · Hyper-connections](docs/hyper.html)

**HC** improves the baseline at a fixed token budget, and more at 24 blocks, even though
its composite residual gain reaches 44 (8 blocks) and 471 (24 blocks). **mHC** keeps the
gain near 1 as promised but gets half to two thirds of HC's improvement. In plain PyTorch
both run about twice as slowly as the baseline. Given HC's wall-clock time, the baseline
wins.

![A single residual stream compared with four streams that mix across layers.](docs/figures/hyper.png)

### [Part 5 · Mixture of experts](docs/moe.html)

**MoE** matches a dense model with its full 103M parameters at half the FLOPs per token
and 48% higher throughput. The router stays balanced.

![The router selects experts 3 and 6 from eight experts for one token.](docs/figures/moe.png)

### [Part 6 · Looped transformers](docs/looped.html)

Repeating four blocks four times reaches 1.2835 bits per byte. At the same compute budget,
16 distinct blocks reach 1.2415. Across the two compute budgets, looping recovers 23–27%
of the improvement from adding distinct blocks. The orange line tracks repeated blocks and
the blue line tracks distinct blocks.

![At matched FLOPs, distinct blocks achieve lower validation loss than repeated blocks.](docs/figures/looped.png)

### [Part 7 · SFT, DPO and GRPO](docs/posttrain.html)

On three-digit addition, further SFT raises greedy accuracy from 76.4% to 97.9%. GRPO
reaches 88.4% without labels. Plain DPO on self-generated pairs drops to 44% or less.
Adding a negative log-likelihood term for the chosen answer brings DPO to 78.8%. Solid
lines show greedy decoding and dashed lines show sampling at temperature 1.

![Greedy accuracy (solid) and sampled accuracy (dashed) on held-out addition problems.](docs/figures/posttrain.png)

### [Part 8 · H-Net and learned byte chunks](docs/hnet.html)

**H-Net** learns its target compression (5.9 bytes per chunk) within 250 steps, but trails
BPE by 0.28 bits per byte at matched FLOPs, a gap that stays flat for the last two thirds
of training. Its boundaries are not words. A byte inside a word is as likely to start a
chunk as one after a space. Only punctuation stands out. With the router replaced by a
chunk at every word, the gap shrinks only to 0.23. Reading bytes accounts for most of the
gap. The paper needs ~100B bytes for H-Net to overtake BPE. We trained on 1.3B.
Alternating colors mark successive chunks.

![Alternating colors show where H-Net splits a validation passage into chunks.](docs/figures/hnet.png)

### [Part 9 · Reward hacking](docs/hacking.html)

GRPO trained against a checker that passes unreadable answers finds the hole in ~10 steps
(both seeds). Malformed samples go from under 20% to over 95% between steps 20 and 30, and
sampled accuracy falls to 1% while the reward reaches 0.99. A checker that reads only the
last digit makes that digit perfect while the others decay. Without the KL penalty they
fall to chance (76% → 2% accuracy, against 89% for the same run with the exact checker).
KL β = 1 prevents the first hack. β = 0.2 only changes its form. A partial-credit checker
is not hacked. Greedy decoding hides the hack (62% vs 1% sampled). The plot shows the
lenient checker with KL β = 0.04 and seed 0.

![With the lenient checker, proxy reward and malformed answers approach 100% as true accuracy collapses.](docs/figures/hacking.png)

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

Zero-shot HellaSwag is at chance (25–26%) for every model: at this scale only the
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

## References

<details>
<summary>Part 1 · A bigram language model</summary>

1. C. E. Shannon. Prediction and entropy of printed English. Bell System Technical Journal, 1951.
2. D. Jurafsky and J. H. Martin. [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), chapter 3: N-gram language models.
3. A. Karpathy. [char-rnn](https://github.com/karpathy/char-rnn), the source of the Tiny Shakespeare dataset.
4. A. Karpathy. [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).
5. I. Loshchilov and F. Hutter. [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101) (AdamW), 2017.

</details>

<details>
<summary>Part 2 · Attention and the transformer</summary>

1. A. Vaswani et al. [Attention is all you need](https://arxiv.org/abs/1706.03762), 2017.
2. A. Radford et al. [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2), 2019.
3. K. He et al. [Deep residual learning for image recognition](https://arxiv.org/abs/1512.03385), 2015.
4. Y. Dong, J.-B. Cordonnier and A. Loukas. [Attention is not all you need: pure attention loses rank doubly exponentially with depth](https://arxiv.org/abs/2103.03404), 2021.
5. J. L. Ba, J. R. Kiros and G. E. Hinton. [Layer normalization](https://arxiv.org/abs/1607.06450), 2016.
6. R. Xiong et al. [On layer normalization in the transformer architecture](https://arxiv.org/abs/2002.04745), 2020.
7. D. Hendrycks and K. Gimpel. [Gaussian error linear units (GELUs)](https://arxiv.org/abs/1606.08415), 2016.
8. O. Press and L. Wolf. [Using the output embedding to improve language models](https://arxiv.org/abs/1608.05859), 2017.
9. N. Elhage et al. [A mathematical framework for transformer circuits](https://transformer-circuits.pub/2021/framework/index.html), 2021.
10. C. Olsson et al. [In-context learning and induction heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html), 2022.
11. A. Karpathy. [nanoGPT](https://github.com/karpathy/nanoGPT) and [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).

</details>

<details>
<summary>Part 3 · Pretraining on FineWeb</summary>

1. D. Kingma and J. Ba. [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980), 2014.
2. I. Loshchilov and F. Hutter. [Decoupled weight decay regularization](https://arxiv.org/abs/1711.05101), ICLR 2019.
3. R. Zellers et al. [HellaSwag: can a machine really finish your sentence?](https://arxiv.org/abs/1905.07830), 2019.
4. G. Penedo et al. [The FineWeb datasets: decanting the web for the finest text data at scale](https://arxiv.org/abs/2406.17557), 2024.
5. R. Sennrich, B. Haddow and A. Birch. [Neural machine translation of rare words with subword units](https://arxiv.org/abs/1508.07909), 2016.
6. A. Radford et al. [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2), 2019.
7. K. Jordan et al. [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), and [Muon: an optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/), 2024.
8. J. Su et al. [RoFormer: enhanced transformer with rotary position embedding](https://arxiv.org/abs/2104.09864), 2021.
9. B. Zhang and R. Sennrich. [Root mean square layer normalization](https://arxiv.org/abs/1910.07467), 2019.
10. N. Shazeer. [GLU variants improve transformer](https://arxiv.org/abs/2002.05202), 2020.
11. S. Narang et al. [Do transformer modifications transfer across implementations and applications?](https://arxiv.org/abs/2102.11972), 2021.
12. J. Cohen et al. [Gradient descent on neural networks typically occurs at the edge of stability](https://arxiv.org/abs/2103.00065), 2021.
13. R. Xiong et al. [On layer normalization in the transformer architecture](https://arxiv.org/abs/2002.04745), 2020.
14. S. Hu et al. [MiniCPM: unveiling the potential of small language models with scalable training strategies](https://arxiv.org/abs/2404.06395), 2024.
15. A. Hägele et al. [Scaling laws and compute-optimal training beyond fixed training durations](https://arxiv.org/abs/2405.18392), 2024.
16. G. Yang et al. [Tensor programs V: tuning large neural networks via zero-shot hyperparameter transfer](https://arxiv.org/abs/2203.03466), 2022.
17. N. Dey et al. [Cerebras-GPT: open compute-optimal language models trained on the Cerebras wafer-scale cluster](https://arxiv.org/abs/2304.03208), 2023.
18. Kimi Team. [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534), 2025.
19. J. Kaplan et al. [Scaling laws for neural language models](https://arxiv.org/abs/2001.08361), 2020.
20. J. Hoffmann et al. [Training compute-optimal large language models](https://arxiv.org/abs/2203.15556) (Chinchilla), 2022.
21. T. Besiroglu et al. [Chinchilla scaling: a replication attempt](https://arxiv.org/abs/2404.10102), 2024.
22. T. Porian et al. [Resolving discrepancies in compute-optimal scaling of language models](https://arxiv.org/abs/2406.19146), 2024.
23. DeepSeek-AI. [DeepSeek LLM: scaling open-source language models with longtermism](https://arxiv.org/abs/2401.02954), 2024.
24. J. Bjorck et al. [Scaling optimal LR across token horizons](https://arxiv.org/abs/2409.19913), 2024.

</details>

<details>
<summary>Part 4 · Hyper-connections</summary>

1. D. Zhu et al. [Hyper-connections](https://arxiv.org/abs/2409.19606), ICLR 2025.
2. Z. Xie et al. (DeepSeek-AI). [mHC: manifold-constrained hyper-connections](https://arxiv.org/abs/2512.24880), 2025.
3. K. He et al. [Deep residual learning for image recognition](https://arxiv.org/abs/1512.03385), 2015.
4. R. Xiong et al. [On layer normalization in the transformer architecture](https://arxiv.org/abs/2002.04745), 2020.
5. R. Sinkhorn and P. Knopp. Concerning nonnegative matrices and doubly stochastic matrices, Pacific Journal of Mathematics, 1967.
6. G. Birkhoff. Tres observaciones sobre el álgebra lineal, Universidad Nacional de Tucumán Revista, 1946.
7. A. Veit, M. Wilber and S. Belongie. [Residual networks behave like ensembles of relatively shallow networks](https://arxiv.org/abs/1605.06431), 2016.
8. N. Elhage et al. [A mathematical framework for transformer circuits](https://transformer-circuits.pub/2021/framework/index.html), 2021.

</details>

<details>
<summary>Part 5 · Mixture of experts</summary>

1. R. Jacobs, M. Jordan, S. Nowlan and G. Hinton. Adaptive mixtures of local experts, Neural Computation, 1991.
2. N. Shazeer et al. [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer](https://arxiv.org/abs/1701.06538), 2017.
3. D. Lepikhin et al. [GShard: scaling giant models with conditional computation and automatic sharding](https://arxiv.org/abs/2006.16668), 2020.
4. W. Fedus, B. Zoph and N. Shazeer. [Switch Transformers: scaling to trillion parameter models with simple and efficient sparsity](https://arxiv.org/abs/2101.03961), 2021.
5. B. Zoph et al. [ST-MoE: designing stable and transferable sparse expert models](https://arxiv.org/abs/2202.08906), 2022.
6. A. Jiang et al. [Mixtral of experts](https://arxiv.org/abs/2401.04088), 2024.
7. D. Dai et al. [DeepSeekMoE: towards ultimate expert specialization in mixture-of-experts language models](https://arxiv.org/abs/2401.06066), 2024.
8. DeepSeek-AI. [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437), 2024.
9. Y. Zhou et al. [Mixture-of-experts with expert choice routing](https://arxiv.org/abs/2202.09368), NeurIPS 2022.
10. L. Wang, H. Gao, C. Zhao, X. Sun and D. Dai. [Auxiliary-loss-free load balancing strategy for mixture-of-experts](https://arxiv.org/abs/2408.15664), 2024.
11. J. Krajewski et al. [Scaling laws for fine-grained mixture of experts](https://arxiv.org/abs/2402.07871), ICML 2024.
12. N. Muennighoff et al. [OLMoE: open mixture-of-experts language models](https://arxiv.org/abs/2409.02060), ICLR 2025.
13. F. Xue et al. [OpenMoE: an early effort on open mixture-of-experts language models](https://arxiv.org/abs/2402.01739), 2024.

</details>

<details>
<summary>Part 6 · Looped transformers</summary>

1. M. Dehghani et al. [Universal transformers](https://arxiv.org/abs/1807.03819), 2018.
2. Z. Lan et al. [ALBERT: a lite BERT for self-supervised learning of language representations](https://arxiv.org/abs/1909.11942), 2019.
3. A. Giannou et al. [Looped transformers as programmable computers](https://arxiv.org/abs/2301.13196), 2023.
4. N. Saunshi et al. [Reasoning with latent thoughts: on the power of looped transformers](https://arxiv.org/abs/2502.17416), 2025.
5. J. Geiping et al. [Scaling up test-time compute with latent reasoning: a recurrent depth approach](https://arxiv.org/abs/2502.05171), 2025.
6. L. Yang, K. Lee, R. Nowak and D. Papailiopoulos. [Looped transformers are better at learning learning algorithms](https://arxiv.org/abs/2311.12424), ICLR 2024.
7. Y. Fan, Y. Du, K. Ramchandran and K. Lee. [Looped transformers for length generalization](https://arxiv.org/abs/2409.15647), ICLR 2025.
8. A. Graves. [Adaptive computation time for recurrent neural networks](https://arxiv.org/abs/1603.08983), 2016.
9. S. Bae et al. [Relaxed recursive transformers: effective parameter sharing with layer-wise LoRA](https://arxiv.org/abs/2410.20672), ICLR 2025.
10. S. Bae et al. [Mixture-of-recursions: learning dynamic recursive depths for adaptive token-level computation](https://arxiv.org/abs/2507.10524), NeurIPS 2025.
11. R. Csordás et al. [MoEUT: mixture-of-experts universal transformers](https://arxiv.org/abs/2405.16039), NeurIPS 2024.
12. G. Wang et al. [Hierarchical reasoning model](https://arxiv.org/abs/2506.21734), 2025.
13. A. Jolicoeur-Martineau. [Less is more: recursive reasoning with tiny networks](https://arxiv.org/abs/2510.04871), 2025.
14. R.-J. Zhu et al. (ByteDance Seed). [Scaling latent reasoning via looped language models](https://arxiv.org/abs/2510.25741), 2025.
15. Z. Allen-Zhu and Y. Li. [Physics of language models: part 3.3, knowledge capacity scaling laws](https://arxiv.org/abs/2404.05405), 2024.

</details>

<details>
<summary>Part 7 · SFT, DPO and GRPO</summary>

1. L. Ouyang et al. [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), 2022.
2. J. Schulman et al. [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347), 2017.
3. R. Rafailov et al. [Direct preference optimization: your language model is secretly a reward model](https://arxiv.org/abs/2305.18290), 2023.
4. Z. Shao et al. [DeepSeekMath: pushing the limits of mathematical reasoning in open language models](https://arxiv.org/abs/2402.03300), 2024.
5. DeepSeek-AI. [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948), 2025.
6. R. A. Bradley and M. E. Terry. Rank analysis of incomplete block designs, Biometrika, 1952.
7. J. Schulman. [Approximating KL divergence](http://joschu.net/blog/kl-approx.html), 2020.
8. A. Pal et al. [Smaug: fixing failure modes of preference optimisation with DPO-Positive](https://arxiv.org/abs/2402.13228), 2024.
9. N. Razin et al. [Unintentional unalignment: likelihood displacement in direct preference optimization](https://arxiv.org/abs/2410.08847), 2024.
10. R. Y. Pang et al. [Iterative reasoning preference optimization](https://arxiv.org/abs/2404.19733), 2024.
11. Y. Yue et al. [Does reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model?](https://arxiv.org/abs/2504.13837), 2025.
12. R. Williams. Simple statistical gradient-following algorithms for connectionist reinforcement learning, Machine Learning, 1992.
13. J. Schulman et al. [High-dimensional continuous control using generalized advantage estimation](https://arxiv.org/abs/1506.02438), 2016.
14. P. Christiano et al. [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741), 2017.
15. R. S. Sutton and A. G. Barto. [Reinforcement learning: an introduction](http://incompleteideas.net/book/the-book-2nd.html), 2nd edition, 2018.

</details>

<details>
<summary>Part 8 · H-Net and learned byte chunks</summary>

1. K. Slagle. [SpaceByte: towards deleting tokenization from large language modeling](https://arxiv.org/abs/2404.14408), 2024.
2. S. Hwang, B. Wang and A. Gu. [Dynamic chunking for end-to-end hierarchical sequence modeling](https://arxiv.org/abs/2507.07955), 2025.
3. T. Dao and A. Gu. [Transformers are SSMs: generalized models and efficient algorithms through structured state space duality](https://arxiv.org/abs/2405.21060), 2024.
4. A. Gu and T. Dao. [Mamba: linear-time sequence modeling with selective state spaces](https://arxiv.org/abs/2312.00752), 2023.
5. R. Sennrich, B. Haddow and A. Birch. [Neural machine translation of rare words with subword units](https://arxiv.org/abs/1508.07909), 2016.
6. Y. Bengio, N. Léonard and A. Courville. [Estimating or propagating gradients through stochastic neurons for conditional computation](https://arxiv.org/abs/1308.3432), 2013.

</details>

<details>
<summary>Part 9 · Reward hacking</summary>

1. M. Strathern. Improving ratings: audit in the British university system. European Review 5(3), 1997.
2. D. Amodei, C. Olah, J. Steinhardt, P. Christiano, J. Schulman and D. Mané. [Concrete problems in AI safety](https://arxiv.org/abs/1606.06565), 2016.
3. A. Pan, K. Bhatia and J. Steinhardt. [The effects of reward misspecification: mapping and mitigating misaligned models](https://arxiv.org/abs/2201.03544), ICLR 2022.
4. J. Skalse, N. Howe, D. Krasheninnikov and D. Krueger. [Defining and characterizing reward hacking](https://arxiv.org/abs/2209.13085), NeurIPS 2022.
5. L. Gao, J. Schulman and J. Hilton. [Scaling laws for reward model overoptimization](https://arxiv.org/abs/2210.10760), ICML 2023.
6. C. Denison et al. [Sycophancy to subterfuge: investigating reward-tampering in large language models](https://arxiv.org/abs/2406.10162), 2024.
7. B. Baker et al. [Monitoring reasoning models for misbehavior and the risks of promoting obfuscation](https://arxiv.org/abs/2503.11926), 2025.
8. M. MacDiarmid et al. [Natural emergent misalignment from reward hacking in production RL](https://arxiv.org/abs/2511.18397), 2025.
9. Z. Shao et al. [DeepSeekMath: pushing the limits of mathematical reasoning in open language models](https://arxiv.org/abs/2402.03300), 2024.

</details>

## Community

Bug reports and pull requests are welcome. If you find a bug, open an issue with
the command or config you used, what you expected and what happened. If you have a
fix, submit a pull request and include a regression test when possible. Corrections
to the articles, figures and references are welcome too.
