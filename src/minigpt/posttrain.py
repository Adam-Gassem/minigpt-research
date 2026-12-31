"""Post-training on a verifiable task: supervised fine-tuning, DPO and GRPO.

The task is 3-digit addition written with spaced digits, so that every digit is one GPT-2
token:   "4 0 7 + 3 1 9 =" -> " 7 2 6" <end of text>
Answers are checked exactly, which gives every method the same unambiguous reward and
metric: greedy exact-match accuracy on held-out problems. A fixed random 10% of all
(a, b) pairs is held out for evaluation and never trained on.

    uv run python -m minigpt.posttrain sft  --run-name post-sft   # starts from the modern baseline
    uv run python -m minigpt.posttrain dpo  --init runs/post-sft/model.pt --run-name post-dpo
    uv run python -m minigpt.posttrain grpo --init runs/post-sft/model.pt --run-name post-grpo

* SFT maximises the likelihood of the correct answer given the prompt (loss on answer tokens
  only).
* DPO (Rafailov et al. 2023) trains on pairs (chosen, rejected) sampled from the SFT model:
  correct and incorrect answers to the same prompt. Its loss is
  -log sigmoid(beta * [(log pi(c) - log ref(c)) - (log pi(r) - log ref(r))]), a classifier
  whose implicit reward is beta * log(pi / ref); no reward model and no sampling in training.
* GRPO (Shao et al. 2024) samples a group of G answers per prompt from the current policy,
  scores them (1 if correct), and uses the group-normalised reward (r - mean) / std as the
  advantage of every token of an answer, with a PPO-style clipped ratio and a KL penalty to
  the starting model. No value network: the group is the baseline.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from minigpt.fineweb import EOT
from minigpt.logging_utils import RunLogger, git_info
from minigpt.model import GPT
from minigpt.pretrain import TrainConfig

PROMPT_LEN = 8  # "d d d + d d d =" is always 8 GPT-2 tokens
MAX_NEW = 5  # up to 4 answer digits, then end of text


# ---------- the task ----------
# A random 10% of the 10^6 pairs, fixed by its own seed. (A rule on the digits, such as
# "b ends in 0", would make the held-out problems a different distribution from training.)
EVAL_PAIRS = frozenset(random.Random(20261231).sample(range(1_000_000), 100_000))


def is_eval(a: int, b: int) -> bool:
    return 1000 * a + b in EVAL_PAIRS


def problems(n: int, split: str, seed: int) -> list[tuple[int, int]]:
    """n distinct (a, b) pairs with a, b in [0, 999] from the train or eval split."""
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        a, b = rng.randrange(1000), rng.randrange(1000)
        if (a, b) in seen or is_eval(a, b) != (split == "eval"):
            continue
        seen.add((a, b))
        out.append((a, b))
    return out


def prompt_text(a: int, b: int) -> str:
    return " ".join(f"{a:03d}") + " + " + " ".join(f"{b:03d}") + " ="


def answer_text(s: int) -> str:
    return " " + " ".join(str(s))


class Codec:
    def __init__(self) -> None:
        import tiktoken

        self.enc = tiktoken.get_encoding("gpt2")

    def prompts(self, probs: list[tuple[int, int]]) -> torch.Tensor:
        ids = [self.enc.encode(prompt_text(a, b)) for a, b in probs]
        assert all(len(i) == PROMPT_LEN for i in ids)
        return torch.tensor(ids)

    def answer(self, s: int) -> list[int]:
        return self.enc.encode(answer_text(s)) + [EOT]

    def show(self, completion: list[int]) -> str:
        """Readable text of a completion; padding rows (no text) are shown as <pad N>."""
        return "".join(f"<pad {t}>" if t >= self.enc.n_vocab else self.enc.decode([t])
                       for t in completion if t != EOT)  # fmt: skip

    def parse(self, completion: list[int]) -> int | None:
        """The integer an answer spells, or None if it is not a well-formed answer."""
        if EOT not in completion:
            return None
        body = completion[: completion.index(EOT)]
        if any(t >= self.enc.n_vocab for t in body):  # a padding row of the embedding: no text
            return None
        text = self.enc.decode(body)
        digits = text.split()
        if not digits or not all(len(d) == 1 and d.isdigit() for d in digits):
            return None
        if len(digits) > 1 and digits[0] == "0":
            return None
        return int("".join(digits))


def rewards(codec: Codec, probs, completions: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [
            float(codec.parse(c) == a + b)
            for (a, b), c in zip(probs, completions.tolist(), strict=True)
        ]
    )


# ---------- flawed checkers, for the reward-hacking study ----------
# GRPO can be trained on one of these instead of the exact checker; accuracy is always
# measured with the exact one.
#   exact       the correct answer, well formed
#   lenient     as exact, but an answer the checker cannot read passes (a buggy harness that
#               counts a crash as a success)
#   last_digit  only the last digit is checked (an under-specified test)
#   partial     the share of digit positions, aligned from the right, that are correct
#               (a well-meant shaped reward)
REWARDS = ("exact", "lenient", "last_digit", "partial")


def proxy_reward(kind: str, parsed: int | None, target: int) -> float:
    if kind == "exact":
        return float(parsed == target)
    if kind == "lenient":
        return 1.0 if parsed is None else float(parsed == target)
    if parsed is None:
        return 0.0
    if kind == "last_digit":
        return float(parsed % 10 == target % 10)
    if kind == "partial":
        got, want = str(parsed), str(target)
        n = max(len(got), len(want))
        return sum(x == y for x, y in zip(got.rjust(n), want.rjust(n), strict=True)) / n
    raise ValueError(f"unknown reward {kind!r}")


def proxy_rewards(kind: str, codec: Codec, probs, completions: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [
            proxy_reward(kind, codec.parse(c), a + b)
            for (a, b), c in zip(probs, completions.tolist(), strict=True)
        ]
    )


def answer_stats(codec: Codec, probs, completions: torch.Tensor) -> dict:
    """Share of malformed answers and mean number of digits of the well-formed ones."""
    parsed = [codec.parse(c) for c in completions.tolist()]
    ok = [len(str(v)) for v in parsed if v is not None]
    return {"malformed": 1 - len(ok) / len(parsed),
            "answer_digits": sum(ok) / len(ok) if ok else 0.0}  # fmt: skip


# ---------- model utilities ----------
def load(path: str | Path, device: str) -> tuple[GPT, TrainConfig]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    known = {f.name for f in dataclasses.fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items() if k in known})
    model = GPT(cfg.model_config())
    model.load_state_dict(ckpt["model"])
    return model.to(device), cfg


def completion_mask(completions: torch.Tensor) -> torch.Tensor:
    """1 for answer tokens up to and including the first end of text, 0 after it."""
    is_eot = (completions == EOT).int()
    after = (is_eot.cumsum(dim=1) - is_eot) > 0  # strictly after the first EOT
    return (~after).float()


def token_logprobs(model, prompts: torch.Tensor, completions: torch.Tensor) -> torch.Tensor:
    """log p(completion token | everything before it), shape (B, len(completion))."""
    seq = torch.cat([prompts, completions], dim=1)
    logits, _ = model(seq[:, :-1])
    logp = F.log_softmax(logits[:, prompts.size(1) - 1 :].float(), dim=-1)
    return logp.gather(-1, completions.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def sample(model, prompts: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Answers of MAX_NEW tokens (greedy if temperature == 0), EOT-filled after the first EOT."""
    seq, done = prompts, torch.zeros(len(prompts), dtype=torch.bool, device=prompts.device)
    for _ in range(MAX_NEW):
        logits = model(seq)[0][:, -1].float()
        if temperature == 0:
            nxt = logits.argmax(dim=-1)
        else:
            nxt = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1).squeeze(-1)
        nxt = torch.where(done, torch.full_like(nxt, EOT), nxt)
        done |= nxt == EOT
        seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
    return seq[:, prompts.size(1) :]


@torch.no_grad()
def accuracy(
    model, codec: Codec, probs, device: str, temperature: float = 0.0, batch: int = 500
) -> float:
    was = model.training
    model.eval()
    correct = 0.0
    for i in range(0, len(probs), batch):
        chunk = probs[i : i + batch]
        with torch.autocast(
            device.split(":")[0], torch.bfloat16, enabled=device.startswith("cuda")
        ):
            comp = sample(model, codec.prompts(chunk).to(device), temperature)
        correct += rewards(codec, chunk, comp.cpu()).sum().item()
    model.train(was)
    return correct / len(probs)


@torch.no_grad()
def proxy_eval(model, codec: Codec, probs, cfg) -> dict:
    """Greedy answers scored by the training checker, with their malformed share and length."""
    was = model.training
    model.eval()
    with torch.autocast(cfg.device.split(":")[0], torch.bfloat16,
                        enabled=cfg.device.startswith("cuda")):  # fmt: skip
        comp = sample(model, codec.prompts(probs).to(cfg.device), 0.0).cpu()
    model.train(was)
    return {"eval_proxy": proxy_rewards(cfg.reward, codec, probs, comp).mean().item()}


def pad_answers(answers: list[list[int]]) -> torch.Tensor:
    return torch.tensor([a + [EOT] * (MAX_NEW - len(a)) for a in answers])


# ---------- losses ----------
def sft_loss(model, prompts: torch.Tensor, answers: torch.Tensor) -> torch.Tensor:
    lp = token_logprobs(model, prompts, answers)
    mask = completion_mask(answers)
    return -(lp * mask).sum() / mask.sum()


def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pair DPO loss and implicit reward margin, from summed answer log-probabilities."""
    margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    return -F.logsigmoid(margin), margin


def group_advantages(r: torch.Tensor, group: int) -> torch.Tensor:
    """(r - group mean) / (group std + eps): zero for groups whose answers all score the same."""
    g = r.view(-1, group)
    return ((g - g.mean(dim=1, keepdim=True)) / (g.std(dim=1, keepdim=True) + 1e-4)).view(-1)


def grpo_loss(lp, old_lp, ref_lp, adv, mask, clip: float, beta: float) -> torch.Tensor:
    """Clipped policy-gradient loss plus the k3 KL estimate to the reference, per GRPO.

    Each answer's token losses are averaged over its length, then over the batch.
    """
    ratio = torch.exp(lp - old_lp)
    a = adv.unsqueeze(1)
    pg = -torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    kl = torch.exp(ref_lp - lp) - (ref_lp - lp) - 1  # unbiased, always >= 0
    per_token = pg + beta * kl
    return ((per_token * mask).sum(dim=1) / mask.sum(dim=1)).mean()


# ---------- training ----------
@dataclass
class PostConfig:
    mode: str = "sft"
    init: str = "runs/fineweb-swiglu-s0/model.pt"
    run_name: str = ""
    runs_dir: str = "runs"
    seed: int = 0
    steps: int = 300
    batch_size: int = 64  # prompts per step
    lr: float = 1e-4
    warmup: int = 20
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_interval: int = 25
    eval_problems: int = 2000
    train_problems: int = 20000  # SFT: size of the training set (examples repeat across epochs)
    # DPO
    beta: float = 0.1
    dpo_nll: float = 0.0  # weight of an NLL term on the chosen answer (RPO, Pang et al. 2024)
    dpo_prompts: int = 4000  # prompts sampled to build preference pairs
    dpo_samples: int = 8
    # GRPO
    group: int = 8
    clip: float = 0.2
    kl_beta: float = 0.04
    inner_steps: int = 1  # optimizer steps per sampled batch; > 1 makes the clipping active
    temperature: float = 1.0
    reward: str = "exact"  # GRPO's training reward; see REWARDS
    wandb: bool = False
    wandb_project: str = "minigpt"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def lr_at(step: int, cfg: PostConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


def build_pairs(model, codec: Codec, probs, cfg: PostConfig):
    """(prompt, chosen, rejected) triples: a correct and an incorrect sample for one prompt."""
    triples, n_correct = [], 0
    for i in range(0, len(probs), 256):
        chunk = probs[i : i + 256]
        prompts = codec.prompts(chunk).repeat_interleave(cfg.dpo_samples, 0).to(cfg.device)
        with torch.autocast(
            cfg.device.split(":")[0], torch.bfloat16, enabled=cfg.device.startswith("cuda")
        ):
            comp = sample(model, prompts, cfg.temperature).cpu()
        rep = [p for p in chunk for _ in range(cfg.dpo_samples)]
        r = rewards(codec, rep, comp).view(len(chunk), cfg.dpo_samples)
        n_correct += r.sum().item()
        comp = comp.view(len(chunk), cfg.dpo_samples, -1)
        for j, row in enumerate(r):
            good, bad = (row == 1).nonzero().flatten(), (row == 0).nonzero().flatten()
            if len(good) and len(bad):
                triples.append((chunk[j], comp[j, good[0]], comp[j, bad[0]]))
    return triples, n_correct / (len(probs) * cfg.dpo_samples)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("mode", choices=["sft", "dpo", "grpo"])
    for f in dataclasses.fields(PostConfig):
        if f.name == "mode":
            continue
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            p.add_argument(flag, action="store_true")
        else:
            caster = {"int": int, "float": float}.get(f.type, str)
            p.add_argument(flag, type=caster, default=f.default)
    args = vars(p.parse_args(argv))
    cfg = PostConfig(**args)
    if cfg.reward not in REWARDS:
        raise SystemExit(f"--reward must be one of {REWARDS}")
    cfg.run_name = cfg.run_name or f"post-{cfg.mode}-s{cfg.seed}"
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    codec = Codec()
    model, base_cfg = load(cfg.init, cfg.device)
    ref = None
    if cfg.mode in ("dpo", "grpo"):  # frozen copy of the starting model
        ref, _ = load(cfg.init, cfg.device)
        ref.eval().requires_grad_(False)
    eval_set = problems(cfg.eval_problems, "eval", seed=1234)
    train_set = problems(cfg.train_problems, "train", seed=cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95),
                            weight_decay=cfg.weight_decay)  # fmt: skip
    amp = dict(device_type=cfg.device.split(":")[0], dtype=torch.bfloat16,
               enabled=cfg.device.startswith("cuda"))  # fmt: skip

    extra = {}
    pairs = None
    if cfg.mode == "dpo":
        t0 = time.perf_counter()
        pairs, sample_acc = build_pairs(model, codec, train_set[: cfg.dpo_prompts], cfg)
        extra = {"dpo_pairs": len(pairs), "dpo_sample_accuracy": sample_acc,
                 "dpo_pair_seconds": time.perf_counter() - t0}  # fmt: skip
        print(f"built {len(pairs)} preference pairs (sample accuracy {sample_acc:.3f})")
        if not pairs:
            raise SystemExit("no prompt had both a correct and an incorrect sample")

    logger = RunLogger(
        run_dir=Path(cfg.runs_dir) / cfg.run_name,
        fields=[
            "loss",
            "lr",
            "grad_norm",
            "train_reward",
            "margin",
            "chosen_shift",
            "rejected_shift",
            "kl",
            "eval_acc",
            "eval_acc_t1",
            "true_reward",
            "malformed",
            "answer_digits",
            "eval_proxy",
            "elapsed_s",
        ],  # fmt: skip
        config={**dataclasses.asdict(cfg), "base": base_cfg.run_name, **extra, **git_info()},
        tags=["posttrain", cfg.mode],
        use_wandb=cfg.wandb,
        wandb_project=cfg.wandb_project,
        group="posttrain",
        run_name=cfg.run_name,
    )
    t_start = time.perf_counter()
    rng = random.Random(cfg.seed + 1)
    for step in range(cfg.steps + 1):
        if step % cfg.eval_interval == 0 or step == cfg.steps:
            acc = accuracy(model, codec, eval_set, cfg.device)
            acc_t1 = accuracy(model, codec, eval_set[:500], cfg.device, temperature=1.0)
            extra_eval = {}
            if cfg.reward != "exact":  # what the flawed checker thinks of the same answers
                extra_eval = proxy_eval(model, codec, eval_set[:500], cfg)
            logger.log(step, eval_acc=acc, eval_acc_t1=acc_t1,
                       elapsed_s=time.perf_counter() - t_start, **extra_eval)  # fmt: skip
            print(f"step {step:4d} | eval accuracy {acc:.3f} (greedy), {acc_t1:.3f} (T=1)")
        if step == cfg.steps:
            break
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        metrics = {}
        if cfg.mode == "sft":
            batch = rng.sample(train_set, cfg.batch_size)
            prompts = codec.prompts(batch).to(cfg.device)
            answers = pad_answers([codec.answer(a + b) for a, b in batch]).to(cfg.device)
            with torch.autocast(**amp):
                loss = sft_loss(model, prompts, answers)
            loss.backward()
        elif cfg.mode == "dpo":
            batch = rng.sample(pairs, min(cfg.batch_size, len(pairs)))
            prompts = codec.prompts([b[0] for b in batch]).to(cfg.device)
            chosen = torch.stack([b[1] for b in batch]).to(cfg.device)
            rejected = torch.stack([b[2] for b in batch]).to(cfg.device)
            mc, mr = completion_mask(chosen), completion_mask(rejected)
            with torch.autocast(**amp):
                pi_c = (token_logprobs(model, prompts, chosen) * mc).sum(1)
                pi_r = (token_logprobs(model, prompts, rejected) * mr).sum(1)
                with torch.no_grad():
                    ref_c = (token_logprobs(ref, prompts, chosen) * mc).sum(1)
                    ref_r = (token_logprobs(ref, prompts, rejected) * mr).sum(1)
            losses, margin = dpo_loss(pi_c, pi_r, ref_c, ref_r, cfg.beta)
            loss = losses.mean()
            if cfg.dpo_nll:  # keep the chosen answers likely, not just likelier than the rejected
                loss = loss + cfg.dpo_nll * (-pi_c / mc.sum(1)).mean()
            loss.backward()
            metrics = {
                "margin": margin.mean().item(),
                "train_reward": (margin > 0).float().mean().item(),
                # how far the policy moved each answer's log-probability from the reference
                "chosen_shift": (pi_c - ref_c).mean().item(),
                "rejected_shift": (pi_r - ref_r).mean().item(),
            }
        else:  # grpo
            batch = rng.sample(train_set, cfg.batch_size)
            rep = [p for p in batch for _ in range(cfg.group)]
            prompts = codec.prompts(rep).to(cfg.device)
            with torch.autocast(**amp):
                comp = sample(model.eval(), prompts, cfg.temperature)
            model.train()
            r = proxy_rewards(cfg.reward, codec, rep, comp.cpu())
            true_r = rewards(codec, rep, comp.cpu()) if cfg.reward != "exact" else r
            adv = group_advantages(r, cfg.group).to(cfg.device)
            mask = completion_mask(comp)
            with torch.no_grad(), torch.autocast(**amp):
                old_lp = token_logprobs(model, prompts, comp)
                ref_lp = token_logprobs(ref, prompts, comp)
            for inner in range(cfg.inner_steps):
                with torch.autocast(**amp):
                    lp = token_logprobs(model, prompts, comp)
                    loss = grpo_loss(lp, old_lp, ref_lp, adv, mask, cfg.clip, cfg.kl_beta)
                loss.backward()
                if inner < cfg.inner_steps - 1:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            kl = ((torch.exp(ref_lp - lp) - (ref_lp - lp) - 1) * mask).sum() / mask.sum()
            metrics = {"train_reward": r.mean().item(), "true_reward": true_r.mean().item(),
                       "kl": kl.item(), **answer_stats(codec, rep, comp.cpu())}  # fmt: skip
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 5 == 0:
            logger.log(step, loss=loss.item(), lr=lr, grad_norm=grad_norm.item(),
                       elapsed_s=time.perf_counter() - t_start, **metrics)  # fmt: skip

    torch.save({"model": model.state_dict(), "config": dataclasses.asdict(base_cfg)},
               logger.run_dir / "model.pt")  # fmt: skip
    examples = []
    for a, b in eval_set[:8]:
        comp = sample(model.eval(), codec.prompts([(a, b)]).to(cfg.device), 0.0)[0].tolist()
        parsed = codec.parse(comp)
        examples.append({"prompt": prompt_text(a, b), "answer": codec.show(comp), "tokens": comp,
                         "correct": parsed == a + b,
                         "proxy": proxy_reward(cfg.reward, parsed, a + b)})  # fmt: skip
    logger.summary(final_eval_acc=acc, final_eval_acc_t1=acc_t1, examples=examples,
                   wall_time_s=time.perf_counter() - t_start, **extra)  # fmt: skip
    logger.close()
    print(json.dumps({"final_eval_acc": acc}))


if __name__ == "__main__":
    main()
