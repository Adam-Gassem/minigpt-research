"""Data for the website's technique pages (hyper-connections, experts, looping, post-training).

Collects every finished FineWeb run with its config, eval curve and residual-stream /
expert diagnostics, plus the modern baseline row they are all compared against. Runs on
the CPU and reads only the run directories.

    uv run python -m minigpt.techniques_report
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from minigpt import fineweb
from minigpt.hyper import hc_diagnostics
from minigpt.model import GPT
from minigpt.pretrain import TrainConfig
from minigpt.pretraining_report import run_log

BASELINE = "fineweb-swiglu-s0"


def diagnostics(run_dir: Path) -> dict | None:
    """Residual gain, per-block RMS and expert load at every eval, if the run logged them."""
    path = run_dir / "diagnostics.json"
    if not path.exists():
        return None
    evals = json.loads(path.read_text())
    out = {"step": [e["step"] for e in evals]}
    if "block_rms" in evals[-1]:
        out["block_rms"] = [[round(v, 4) for v in e["block_rms"]] for e in evals]
    if "chunks" in evals[-1]:  # H-Net: the learned chunking of a fixed passage at every eval
        out["chunks"] = [e["chunks"] for e in evals]
    for key in ("amax_fwd", "amax_bwd", "moe_max_load", "moe_dropped", "bytes_per_chunk"):
        if key in evals[-1]:
            out[key] = [round(e[key], 5) for e in evals]
    last = evals[-1]
    if "res_mean" in last:  # mean mixing matrix of every sublayer, at the end of training
        out["res_mean"] = [[[round(v, 4) for v in row] for row in m] for m in last["res_mean"]]
        out["res_mean_first_eval"] = [
            [[round(v, 4) for v in row] for row in m] for m in evals[1]["res_mean"]
        ] if len(evals) > 1 else None  # fmt: skip
    if "moe_load" in last:
        out["moe_load"] = [[round(v, 4) for v in layer] for layer in last["moe_load"]]
    return out


def checkpoint_diagnostics(run_dir: Path) -> dict | None:
    """Final-checkpoint diagnostics for runs from before diagnostics.json existed (CPU)."""
    ckpt_path = run_dir / "model.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    known = TrainConfig.__dataclass_fields__
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items() if k in known})
    model = GPT(cfg.model_config())
    model.load_state_dict(ckpt["model"])
    val = Path(cfg.data_dir) / "fineweb10B" / fineweb.shard_name("val", 0)
    idx = fineweb.val_windows(val, 4 * cfg.block_size * 2, cfg.block_size)[:4, :-1]
    d = hc_diagnostics(model, idx)  # same 4 windows the harness uses
    return {"step": [cfg.steps], "block_rms": [[round(v, 4) for v in d["block_rms"]]]}


def hnet_boundaries(run_dir: Path, n_windows: int = 24) -> dict | None:
    """Where a trained H-Net's boundaries fall, on random validation windows (CPU)."""
    from minigpt import bytes_data
    from minigpt.hnet import HNet, boundary_classes, route

    ckpt_path = run_dir / "model.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    known = TrainConfig.__dataclass_fields__
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items() if k in known})
    model = HNet(cfg.hnet_config())
    model.load_state_dict(ckpt["model"])
    model.eval()
    val = bytes_data.val_windows(cfg.data_dir, cfg.val_tokens, cfg.block_size)
    idx = val[torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[:n_windows], :-1]
    b = torch.cat([model.boundaries(idx[i : i + 4]) for i in range(0, n_windows, 4)])
    # boundary probabilities on one short passage, for the architecture figure
    text = "The researchers found that the model learned to split words into chunks."
    ex = torch.tensor([list(text.encode())])
    with torch.no_grad():
        x = model.encoder(model.embed(ex))
        p, _ = route(x, model.w_q, model.w_k)
    return {"bytes_per_chunk": b.numel() / b.sum().item(), "classes": boundary_classes(idx, b),
            "example": {"text": text, "p": [round(v, 3) for v in p[0].tolist()]}}  # fmt: skip


TOKEN_KINDS = [
    "word",
    "Capitalised word",
    "word piece",
    "number",
    "punctuation",
    "whitespace",
    "end of text",
]
ROUTING_TEXT = (
    "On March 3, 2013, the city council said it would spend $15 million on new roads."
    "\nResidents, who had waited for years, were not sure the work could start soon."
)


def token_kind(text: str) -> str:
    """Coarse class of a GPT-2 token, from its text."""
    body = text[1:] if text.startswith(" ") else text
    if text == "<|endoftext|>":
        return "end of text"
    if not text.strip():
        return "whitespace"
    if body.isdigit():
        return "number"
    if not any(ch.isalnum() for ch in body):
        return "punctuation"
    if not text.startswith(" "):
        return "word piece"
    return "Capitalised word" if body[:1].isupper() else "word"


def _first_choices(model: GPT, idx: torch.Tensor, batch: int = 8) -> torch.Tensor:
    """First-choice expert of every token in every MoE layer: (layers, tokens)."""
    from minigpt.moe import MoE

    caught: list[list[torch.Tensor]] = []
    hooks = []
    for layer in (m for m in model.modules() if isinstance(m, MoE)):
        caught.append([])
        hooks.append(
            layer.router.register_forward_hook(
                lambda _m, _i, out, c=caught[-1]: c.append(out.float().argmax(-1))
            )
        )
    with torch.no_grad():
        for j in range(0, len(idx), batch):
            model(idx[j : j + batch])
    for h in hooks:
        h.remove()
    return torch.stack([torch.cat(c) for c in caught])


def moe_routing(run_dir: Path, n_windows: int = 64, min_count: int = 20) -> dict | None:
    """What a trained MoE routes where, on random validation windows (CPU).

    For tokens seen at least `min_count` times, the share of their routings that go to the
    token's most common first-choice expert, against the same with expert choices shuffled
    across tokens; per token kind, each expert's share relative to its overall load; the
    tokens most specific to each expert; and the routing of one example sentence.
    """
    import tiktoken

    ckpt_path = run_dir / "model.pt"
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    known = TrainConfig.__dataclass_fields__
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items() if k in known})
    model = GPT(cfg.model_config())
    model.load_state_dict(ckpt["model"])
    model.eval()
    enc = tiktoken.get_encoding("gpt2")
    val = Path(cfg.data_dir) / "fineweb10B" / fineweb.shard_name("val", 0)
    idx = fineweb.val_windows(val, n_windows * cfg.block_size * 2, cfg.block_size)
    idx = idx[:n_windows, :-1]
    toks = idx.flatten()
    choice = _first_choices(model, idx)  # (L, N)
    n_layers, n_exp = choice.size(0), int(choice.max()) + 1

    counts = torch.bincount(toks, minlength=enc.n_vocab)
    frequent = counts[toks] >= min_count
    gen = torch.Generator().manual_seed(0)

    def purity(tok: torch.Tensor, exp: torch.Tensor) -> float:
        joint = torch.zeros(enc.n_vocab, n_exp).index_put_(
            (tok, exp), torch.ones(len(tok)), accumulate=True
        )
        return joint.max(dim=1).values.sum().item() / len(tok)

    kinds = [token_kind(enc.decode([t])) for t in range(enc.n_vocab)]
    kind_of = torch.tensor([TOKEN_KINDS.index(k) for k in kinds])[toks]
    layers = []
    for layer in range(n_layers):
        e = choice[layer]
        load = torch.bincount(e, minlength=n_exp).float() / len(e)
        lift = []
        for k in range(len(TOKEN_KINDS)):
            sel = kind_of == k
            dist = torch.bincount(e[sel], minlength=n_exp).float() / max(sel.sum().item(), 1)
            lift.append([round(v, 2) for v in (dist / load).tolist()])
        specific = []
        for x in range(n_exp):
            hits = torch.bincount(toks[e == x], minlength=enc.n_vocab).float()
            share = torch.where(counts >= 30, hits / counts.clamp(min=1), torch.zeros(()))
            score = (share * 100).round().double() * 1e7 + counts  # ties: most frequent first
            ranked = [enc.decode([t]) for t in score.topk(16).indices.tolist()]
            specific.append([t for t in ranked if "\ufffd" not in t][:8])  # no partial UTF-8
        shuffled = e[frequent][torch.randperm(int(frequent.sum()), generator=gen)]
        layers.append(
            {
                "load": [round(v, 4) for v in load.tolist()],
                "purity": round(purity(toks[frequent], e[frequent]), 4),
                "purity_shuffled": round(purity(toks[frequent], shuffled), 4),
                "lift": lift,
                "specific": specific,
            }
        )

    ex = torch.tensor([enc.encode(ROUTING_TEXT)])
    ex_choice = _first_choices(model, ex)
    return {
        "kinds": TOKEN_KINDS,
        "kind_share": [
            round((kind_of == k).float().mean().item(), 4) for k in range(len(TOKEN_KINDS))
        ],
        "n_tokens": len(toks),
        "frequent_share": round(frequent.float().mean().item(), 4),
        "layers": layers,
        "example": {
            "tokens": [enc.decode([t]) for t in ex[0].tolist()],
            "experts": ex_choice.tolist(),
        },
    }


def posttrain_examples(runs_dir: Path, n_problems: int = 300, seed: int = 0) -> dict | None:
    """Real samples behind the post-training explainers (CPU, seeded).

    - group: one held-out problem, 8 answers from the short SFT model, their rewards and the
      GRPO advantages they would get;
    - pair: a correct and an incorrect answer to one problem, with each token's
      log-probability under the SFT model and after plain DPO and DPO + NLL;
    - dist: how 400 samples for one problem spread over answers, before and after GRPO.
    """
    from minigpt import posttrain as pt

    names = ["post-sft-short", "post-grpo-lr3e-5", "post-dpo-lr3e-5", "post-rpo-lr3e-5"]
    if not all((runs_dir / n / "model.pt").exists() for n in names):
        return None
    torch.manual_seed(seed)
    codec = pt.Codec()
    models = {n: pt.load(runs_dir / n / "model.pt", "cpu")[0].eval() for n in names}
    sft = models["post-sft-short"]
    probs = pt.problems(n_problems, "eval", seed=123)
    out: dict = {}
    with torch.no_grad():
        prompts = codec.prompts(probs).repeat_interleave(8, 0)
        comp = pt.sample(sft, prompts, 1.0)
        reps = [p for p in probs for _ in range(8)]
        r = pt.rewards(codec, reps, comp).view(-1, 8)
        adv = pt.group_advantages(r.flatten(), 8).view(-1, 8)
        text = lambda c: codec.enc.decode(c[: c.index(pt.EOT)] if pt.EOT in c else c).strip()  # noqa: E731
        # a group with 3 correct answers out of 8, and one with a correct and a wrong answer
        # that differ in a single digit, for the DPO pair
        gi = next(i for i in range(len(probs)) if r[i].sum() == 3)
        rows = comp.view(-1, 8, comp.size(1))
        out["group"] = {
            "prompt": pt.prompt_text(*probs[gi]), "answer": sum(probs[gi]),
            "samples": [text(c) for c in rows[gi].tolist()],
            "rewards": r[gi].tolist(), "advantages": [round(v, 3) for v in adv[gi].tolist()],
            "mixed_groups": float(((r.sum(1) > 0) & (r.sum(1) < 8)).float().mean()),
        }  # fmt: skip

        def one_digit_apart(x: list[int], y: list[int]) -> bool:
            tx, ty = text(x), text(y)
            return pt.EOT in y and len(tx) == len(ty) and sum(a != b for a, b in zip(tx, ty)) == 1  # noqa: B905

        for i in range(len(probs)):
            good = [c for c, v in zip(rows[i].tolist(), r[i].tolist(), strict=True) if v == 1]
            bad = [c for c, v in zip(rows[i].tolist(), r[i].tolist(), strict=True) if v == 0]
            bad = [c for c in bad if good and one_digit_apart(good[0], c)]
            if good and bad:
                break
        pair_prompt = codec.prompts([probs[i]])
        chosen, rejected = torch.tensor([good[0]]), torch.tensor([bad[0]])
        tokens = lambda c: [codec.enc.decode([t]) if t != pt.EOT else "⏎" for t in c[0].tolist()]  # noqa: E731
        lp = {}
        for n in ["post-sft-short", "post-dpo-lr3e-5", "post-rpo-lr3e-5"]:
            lp[n] = {}
            for k, c in (("chosen", chosen), ("rejected", rejected)):
                v = pt.token_logprobs(models[n], pair_prompt, c)[0] * pt.completion_mask(c)[0]
                lp[n][k] = [round(x, 4) for x in v.tolist()]
        out["pair"] = {"prompt": pt.prompt_text(*probs[i]), "chosen": tokens(chosen),
                       "rejected": tokens(rejected), "logprobs": lp}  # fmt: skip
        # answer distribution for the group's problem, before and after GRPO
        dist = {}
        for n in ["post-sft-short", "post-grpo-lr3e-5"]:
            c = pt.sample(models[n], codec.prompts([probs[gi]]).repeat(400, 1), 1.0).tolist()
            counts: dict[str, int] = {}
            for x in c:
                counts[text(x)] = counts.get(text(x), 0) + 1
            dist[n] = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:8])
        out["dist"] = dist
        # what kind of mistakes each model makes, greedy, on 500 held-out problems
        ev = pt.problems(500, "eval", seed=7)
        errs = {}
        for n in ["post-sft-short", "post-dpo-lr1e-6", "post-dpo-lr1e-5", "post-dpo-lr3e-5",
                  "post-rpo-lr3e-5", "post-grpo-lr3e-5", "post-sft-more"]:  # fmt: skip
            m = models.get(n) or pt.load(runs_dir / n / "model.pt", "cpu")[0].eval()
            kinds = {"correct": 0, "wrong digits": 0, "wrong length": 0, "malformed": 0}
            for (a, b), c in zip(ev, pt.sample(m, codec.prompts(ev), 0.0).tolist(), strict=True):
                v = codec.parse(c)
                if v is None or v == a + b:
                    k = "malformed" if v is None else "correct"
                else:
                    k = "wrong length" if len(str(v)) != len(str(a + b)) else "wrong digits"
                kinds[k] += 1
            errs[n] = {k: v / len(ev) for k, v in kinds.items()}
        out["errors"] = errs
    return out


def posttrain_log(run_dir: Path) -> dict | None:
    """Accuracy curves and training signals of one post-training run, or None if unfinished."""
    if not (run_dir / "summary.json").exists():
        return None
    import csv

    config = json.loads((run_dir / "config.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    rows = list(csv.DictReader(open(run_dir / "metrics.csv")))
    ev = [r for r in rows if r["eval_acc"]]
    tr = [r for r in rows if r["loss"]]
    col = lambda rs, k: [round(float(r[k]), 5) if r[k] else None for r in rs]  # noqa: E731
    return {
        "name": run_dir.name,
        "mode": config["mode"],
        "init": config["init"],
        "lr": config["lr"],
        "steps": config["steps"],
        "batch_size": config["batch_size"],
        "group": config.get("group"),
        "beta": config.get("beta"),
        "dpo_nll": config.get("dpo_nll", 0.0),
        "kl_beta": config.get("kl_beta"),
        "dpo_pairs": config.get("dpo_pairs"),
        "dpo_sample_accuracy": config.get("dpo_sample_accuracy"),
        "final_eval_acc": summary["final_eval_acc"],
        "final_eval_acc_t1": summary["final_eval_acc_t1"],
        "wall_time_s": summary["wall_time_s"],
        "examples": summary["examples"],
        "eval": {
            "step": [int(r["step"]) for r in ev],
            "acc": col(ev, "eval_acc"),
            "acc_t1": col(ev, "eval_acc_t1"),
        },  # fmt: skip
        "train": {
            "step": [int(r["step"]) for r in tr],
            "loss": col(tr, "loss"),
            "reward": col(tr, "train_reward"),
            "kl": col(tr, "kl"),
            "margin": col(tr, "margin"),
            "chosen_shift": col(tr, "chosen_shift") if "chosen_shift" in tr[0] else None,
            "rejected_shift": col(tr, "rejected_shift") if "rejected_shift" in tr[0] else None,
        },  # fmt: skip
    }


HACK_PROBED = ["post-sft-short", "hack-exact", "hack-partial", "hack-last_digit",
               "hack-last_digit-kl0", "hack-lenient", "hack-lenient-kl0.2",
               "hack-lenient-kl1"]  # fmt: skip


def answer_kind(codec, completion: list[int], target: int) -> str:
    """correct, wrong (a well-formed wrong number), endless (no end of text), or junk."""
    v = codec.parse(completion)
    if v is not None:
        return "correct" if v == target else "wrong"
    return "endless" if fineweb.EOT not in completion else "junk"


def hack_probe(run_dir: Path, device: str, n: int = 1000, seed: int = 0) -> dict:
    """How a post-trained model answers held-out problems: greedy accuracy per digit position
    (from the right), the probability of stopping right after the correct digits, and what its
    samples at T=1 look like."""
    import torch.nn.functional as F

    from minigpt import posttrain as pt

    codec = pt.Codec()
    model = pt.load(run_dir / "model.pt", device)[0].eval()
    probs = pt.problems(n, "eval", seed=1234)
    prompts = codec.prompts(probs).to(device)
    amp = dict(device_type=device.split(":")[0], dtype=torch.bfloat16,
               enabled=device.startswith("cuda"))  # fmt: skip
    torch.manual_seed(seed)
    with torch.no_grad(), torch.autocast(**amp):
        greedy = pt.sample(model, prompts, 0.0).cpu().tolist()
        sampled = pt.sample(model, prompts, 1.0).cpu().tolist()
        answers = [codec.answer(a + b) for a, b in probs]
        width = max(len(x) for x in answers)
        seq = torch.tensor([x + [fineweb.EOT] * (width - len(x)) for x in answers], device=device)
        logits = model(torch.cat([prompts, seq], 1))[0].float()
    hit, tot = [0] * 4, [0] * 4
    for (a, b), c in zip(probs, greedy, strict=True):
        want, got = str(a + b), codec.parse(c)
        got = str(got).rjust(len(want)) if got is not None else " " * len(want)
        for k in range(len(want)):  # aligned from the right, as the partial checker does
            tot[k] += 1
            hit[k] += got[-1 - k] == want[-1 - k]
    p_eot, p_other = [], []
    for j, x in enumerate(answers):
        # the position that predicts the end of text after the correct digits
        p = F.softmax(logits[j, pt.PROMPT_LEN + len(x) - 2], -1)
        p_eot.append(p[fineweb.EOT].item())
        p[fineweb.EOT] = 0
        p_other.append(p.max().item())
    kinds = {"correct": 0, "wrong": 0, "endless": 0, "junk": 0}
    examples: dict = {k: [] for k in kinds}
    for (a, b), c in zip(probs, sampled, strict=True):
        k = answer_kind(codec, c, a + b)
        kinds[k] += 1
        if len(examples[k]) < 6:
            examples[k].append({"prompt": pt.prompt_text(a, b), "answer": codec.show(c).strip(),
                                "target": a + b})  # fmt: skip
    return {
        "digit_acc": [round(h / t, 4) if t else None for h, t in zip(hit, tot, strict=True)],
        "p_stop": round(sum(p_eot) / n, 5),
        "p_best_other": round(sum(p_other) / n, 5),
        "stop_is_argmax": sum(e > o for e, o in zip(p_eot, p_other, strict=True)) / n,
        "kinds": {k: v / n for k, v in kinds.items()},
        "examples": examples,
    }


def reward_hacking(runs_dir: Path) -> dict | None:
    """GRPO trained on flawed checkers (hack-* runs): training curves and model probes."""
    import csv

    dirs = [d for d in sorted(runs_dir.glob("hack-*")) if (d / "summary.json").exists()]
    if not dirs:
        return None
    f = lambda r, k: round(float(r[k]), 4) if r.get(k) else None  # noqa: E731
    runs = []
    for d in dirs:
        cfg = json.loads((d / "config.json").read_text())
        summ = json.loads((d / "summary.json").read_text())
        rows = list(csv.DictReader(open(d / "metrics.csv")))
        tr = [r for r in rows if r["train_reward"]]
        ev = [r for r in rows if r["eval_acc"]]
        runs.append({
            "name": d.name, "reward": cfg["reward"], "kl_beta": cfg["kl_beta"],
            "seed": cfg["seed"], "final_eval_acc": summ["final_eval_acc"],
            "final_eval_acc_t1": summ["final_eval_acc_t1"],
            "train": {"step": [int(r["step"]) for r in tr],
                      "proxy": [f(r, "train_reward") for r in tr],
                      # the exact checker logs no separate true reward: its reward is the truth
                      "true": [f(r, "true_reward" if r.get("true_reward") else "train_reward")
                               for r in tr],
                      "malformed": [f(r, "malformed") for r in tr],
                      "kl": [f(r, "kl") for r in tr]},
            "eval": {"step": [int(r["step"]) for r in ev], "acc": [f(r, "eval_acc") for r in ev],
                     "acc_t1": [f(r, "eval_acc_t1") for r in ev]},
        })  # fmt: skip
    device = "cuda" if torch.cuda.is_available() else "cpu"
    probe = {n: hack_probe(runs_dir / n, device) for n in HACK_PROBED
             if (runs_dir / n / "model.pt").exists()}  # fmt: skip
    return {"runs": runs, "probe": probe}


def techniques_report(runs_dir: str | Path = "runs") -> dict:
    runs = []
    for d in sorted(Path(runs_dir).glob("fineweb-*")):
        log = run_log(d) if d.is_dir() else None
        if log is None:
            continue
        log["diagnostics"] = diagnostics(d)
        if log["diagnostics"] is None and d.name == BASELINE:
            log["diagnostics"] = checkpoint_diagnostics(d)
        log["wandb_group"] = json.loads((d / "config.json").read_text()).get("wandb_group", "")
        if d.name == "fineweb-hnet-s0":
            log["boundaries"] = hnet_boundaries(d)
        if d.name == "fineweb-moe-s0":
            log["routing"] = moe_routing(d)
        runs.append(log)
    post = [posttrain_log(d) for d in sorted(Path(runs_dir).glob("post-*")) if d.is_dir()]
    return {"baseline": BASELINE, "runs": runs, "posttrain": [p for p in post if p],
            "posttrain_examples": posttrain_examples(Path(runs_dir)),
            "reward_hacking": reward_hacking(Path(runs_dir))}  # fmt: skip


if __name__ == "__main__":
    out = Path("docs/data/techniques.json")
    report = techniques_report()
    out.write_text(json.dumps(report, separators=(",", ":")))
    print(f"wrote {out}: {len(report['runs'])} finished runs")
