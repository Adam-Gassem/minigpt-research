"""Analysis behind the website's transformer figures (Part 2).

Everything is computed from a trained checkpoint: exact losses on the full splits, attention
weights, the queries and keys of one head, LayerNorm statistics, residual-stream norms and
the learned position embeddings.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from minigpt.data import CharTokenizer, load_shakespeare
from minigpt.model import GPT, GPTConfig, causal_attention

# The passage repeats "Good morrow, neighbour", which shows heads that look back at a copy.
ATTENTION_TEXT = (
    "GREMIO:\nGood morrow, neighbour Baptista.\n\nBAPTISTA:\nGood morrow, neighbour Gremio.\n"
)
STEP_TEXT = "Good morrow"  # short input for the step-by-step attention figure
# 64 symbols, one character per quantised weight, so 36 attention maps stay small in JSON.
B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def load_gpt(checkpoint: Path, device: str = "cpu") -> tuple[GPT, CharTokenizer]:
    ckpt = torch.load(checkpoint, map_location=device)
    c = ckpt["config"]
    tok = CharTokenizer.__new__(CharTokenizer)
    tok.itos = ckpt["itos"]
    tok.stoi = {ch: i for i, ch in enumerate(tok.itos)}
    config = GPTConfig(
        vocab_size=len(tok.itos),
        block_size=c["block_size"],
        n_layer=c["n_layer"],
        n_head=c["n_head"],
        n_embd=c["n_embd"],
        dropout=0.0,
        residual=c.get("residual", True),
    )
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), tok


@torch.no_grad()
def full_split_loss(model: GPT, data: torch.Tensor, device: str) -> float:
    """Mean loss over every position of a split, in non-overlapping block_size windows."""
    T = model.config.block_size
    n = (len(data) - 1) // T  # full windows; the remainder is scored as one shorter window
    windows = [(s, s + T) for s in range(0, n * T, T)]
    if n * T < len(data) - 1:
        windows.append((n * T, len(data) - 1))
    total, count = 0.0, 0
    for i in range(0, len(windows), 64):
        group = windows[i : i + 64]
        lengths = {e - s for s, e in group}
        for L in lengths:  # windows of equal length go through the model together
            ss = [s for s, e in group if e - s == L]
            x = torch.stack([data[s : s + L] for s in ss]).to(device)
            y = torch.stack([data[s + 1 : s + L + 1] for s in ss]).to(device)
            logits, _ = model(x)
            total += F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum").item()
            count += y.numel()
    return total / count


@torch.no_grad()
def trace(model: GPT, idx: torch.Tensor) -> dict:
    """Run the model block by block and record what the figures need.

    Returns per-layer attention weights (B, H, T, T), queries and keys (B, H, T, d), the
    residual stream before each block and at the end, and each sublayer's output.
    """
    B, T = idx.shape
    H = model.config.n_head
    x = model.tok_emb(idx) + model.pos_emb(torch.arange(T, device=idx.device))
    out = {"att": [], "q": [], "k": [], "v": [], "resid": [x], "attn_out": [], "mlp_out": []}
    for block in model.blocks:
        h = block.ln1(x)
        q, k, v = block.attn.qkv(h).split(model.config.n_embd, dim=-1)
        q, k, v = (t.view(B, T, H, -1).transpose(1, 2) for t in (q, k, v))
        d = q.shape[-1]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
        future = torch.ones(T, T, dtype=torch.bool, device=idx.device).triu(1)
        out["att"].append(scores.masked_fill(future, float("-inf")).softmax(-1))
        out["q"].append(q)
        out["k"].append(k)
        out["v"].append(v)
        a = block.attn(h)
        x = x + a
        m = block.mlp(block.ln2(x))
        x = x + m
        out["attn_out"].append(a)
        out["mlp_out"].append(m)
        out["resid"].append(x)
    # Sanity check: the recorded attention reproduces the fused kernel's output.
    ref = causal_attention(out["q"][-1], out["k"][-1], out["v"][-1])
    assert torch.allclose(out["att"][-1] @ out["v"][-1], ref, atol=1e-4)
    return out


def _quantise(weights: torch.Tensor) -> str:
    """Lower triangle of a (T, T) attention map, row by row, one base64 symbol per weight."""
    T = weights.shape[0]
    levels = (weights.clamp(0, 1) * 63).round().int().tolist()
    return "".join(B64[levels[t][s]] for t in range(T) for s in range(t + 1))


def _r(t: torch.Tensor, nd: int = 3) -> list:
    return torch.round(t.float().cpu() * 10**nd).div(10**nd).tolist()


@torch.no_grad()
def head_statistics(model: GPT, val: torch.Tensor, device: str) -> list[list[dict]]:
    """Average behaviour of every head over validation windows."""
    g = torch.Generator().manual_seed(0)
    T = model.config.block_size
    starts = torch.randint(len(val) - T - 1, (32,), generator=g)
    idx = torch.stack([val[s : s + T] for s in starts]).to(device)
    tr = trace(model, idx)
    pos = torch.arange(T, device=device)
    dist = (pos[:, None] - pos[None, :]).clamp(min=0).float()  # how far back s is from t
    stats = []
    for att in tr["att"]:  # (B, H, T, T)
        layer = []
        for h in range(att.shape[1]):
            a = att[:, h, 1:]  # skip t = 0, which can only attend to itself
            entropy = -(a.clamp_min(1e-12).log() * a).sum(-1).mean().item()
            layer.append(
                {
                    "self": att[:, h].diagonal(dim1=-2, dim2=-1)[:, 1:].mean().item(),
                    "prev": att[:, h].diagonal(offset=-1, dim1=-2, dim2=-1).mean().item(),
                    "distance": (att[:, h] * dist).sum(-1)[:, 1:].mean().item(),
                    "entropy": entropy,
                }
            )
        stats.append([{k: round(v, 3) for k, v in s.items()} for s in layer])
    return stats


def param_breakdown(model: GPT) -> dict:
    C, V, L = model.config.n_embd, model.config.vocab_size, model.config.n_layer
    block = model.blocks[0]

    def n(m):
        return sum(p.numel() for p in m.parameters())

    return {
        "tok_emb": V * C,
        "pos_emb": n(model.pos_emb),
        "attn": n(block.attn),
        "mlp": n(block.mlp),
        "ln": n(block.ln1) + n(block.ln2),
        "block": n(block),
        "n_layer": L,
        "ln_f": n(model.ln_f),
        "total": sum(p.numel() for p in model.parameters()),
    }


@torch.no_grad()
def gpt_report(checkpoint: Path, data_dir: str | Path = "data", device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_gpt(checkpoint, device)
    train, val, _ = load_shakespeare(data_dir)
    cfg = model.config
    H, d = cfg.n_head, cfg.n_embd // cfg.n_head

    # 1. attention maps of every head on the passage
    ids = torch.tensor([tok.encode(ATTENTION_TEXT)], device=device)
    tr = trace(model, ids)
    maps = [[_quantise(att[0, h]) for h in range(H)] for att in tr["att"]]

    # 2. one head, step by step, on a short input. Layer 0's head with the most
    #    previous-character attention gives a pattern that is easy to read.
    stats = head_statistics(model, val, device)
    step_head = max(range(H), key=lambda h: stats[0][h]["prev"])
    sids = torch.tensor([tok.encode(STEP_TEXT)], device=device)
    st = trace(model, sids)
    step = {
        "text": STEP_TEXT,
        "layer": 0,
        "head": step_head,
        "q": _r(st["q"][0][0, step_head]),
        "k": _r(st["k"][0][0, step_head]),
        "v": _r(st["v"][0][0, step_head]),
    }

    # 3. size of raw scores q.k in the trained model, before and after dividing by sqrt(d)
    g = torch.Generator().manual_seed(1)
    starts = torch.randint(len(val) - cfg.block_size - 1, (16,), generator=g)
    batch = torch.stack([val[s : s + cfg.block_size] for s in starts]).to(device)
    bt = trace(model, batch)
    tril = torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool, device=device).tril()
    score_std = []
    for q, k in zip(bt["q"], bt["k"], strict=True):
        raw = (q @ k.transpose(-2, -1))[..., tril]
        score_std.append(round(raw.std().item(), 3))

    # 4. residual stream: RMS per layer, and what each sublayer adds
    def rms(t):
        return t.pow(2).mean(-1).sqrt().mean().item()

    resid = {
        "stream": [round(rms(x), 4) for x in bt["resid"]],
        "attn": [round(rms(a), 4) for a in bt["attn_out"]],
        "mlp": [round(rms(m), 4) for m in bt["mlp_out"]],
    }

    # 5. LayerNorm on one real vector, at every depth: the stream entering each block's first
    #    LayerNorm, and the final LayerNorm, at the "B" of BAPTISTA
    t_ln = ATTENTION_TEXT.index("BAPTISTA:")
    norms = [blk.ln1 for blk in model.blocks] + [model.ln_f]
    layernorm = {
        "position": t_ln,
        "char": ATTENTION_TEXT[t_ln],
        "x": [_r(tr["resid"][i][0, t_ln], 3) for i in range(len(norms))],
        "y": [_r(norm(tr["resid"][i][0, t_ln]), 3) for i, norm in enumerate(norms)],
    }

    # 6. learned position embeddings: cosine similarity of every pair of positions, mapped
    #    from [-1, 1] to one of 64 symbols
    pe = F.normalize(model.pos_emb.weight, dim=-1)
    sim = pe @ pe.T
    levels = ((sim.clamp(-1, 1) + 1) / 2 * 63).round().int().flatten().tolist()
    pos_sim = {
        "size": cfg.block_size,
        "levels": "".join(B64[v] for v in levels),
        "by_distance": [round(sim.diagonal(k).mean().item(), 3) for k in range(cfg.block_size)],
        "norm": _r(model.pos_emb.weight.norm(dim=-1), 3),
    }

    # 7. the initial loss predicted from the init: logits ~ N(0, s^2) with s = sqrt(C) * 0.02
    s = math.sqrt(cfg.n_embd) * 0.02

    return {
        "config": {
            "n_layer": cfg.n_layer,
            "n_head": H,
            "n_embd": cfg.n_embd,
            "head_dim": d,
            "block_size": cfg.block_size,
            "vocab_size": cfg.vocab_size,
        },
        "params": param_breakdown(model),
        "loss": {
            "train": round(full_split_loss(model, train, device), 4),
            "val": round(full_split_loss(model, val, device), 4),
        },
        "attention": {"text": ATTENTION_TEXT, "maps": maps, "alphabet": B64},
        "head_stats": stats,
        "step": step,
        "score_std": score_std,
        "residual": resid,
        "layernorm": layernorm,
        "pos_sim": pos_sim,
        "init": {
            "logit_std": round(s, 4),
            "predicted_loss": round(math.log(cfg.vocab_size) + s**2 / 2, 4),
        },
    }


def overfit_report(
    checkpoint: Path, data_dir: str | Path = "data", device: str | None = None
) -> dict:
    """Exact train and val loss of another checkpoint (the long, overfitted run)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_gpt(checkpoint, device)
    train, val, _ = load_shakespeare(data_dir)
    return {
        "train": round(full_split_loss(model, train, device), 4),
        "val": round(full_split_loss(model, val, device), 4),
    }


def _position_spread(model: GPT, idx: torch.Tensor) -> list[float]:
    """How different the positions of a window stay after each block.

    Ratio of the spread around the window's mean vector to the size of the vectors:
    1 means positions are as different as they are large, 0 means they are all identical.
    """
    T = idx.shape[1]
    h = model.tok_emb(idx) + model.pos_emb(torch.arange(T, device=idx.device))
    out = []
    for block in model.blocks:
        h = block(h)
        spread = (h - h.mean(1, keepdim=True)).norm(dim=-1).mean() / h.norm(dim=-1).mean()
        out.append(round(spread.item(), 4))
    return out


@torch.no_grad()
def _update_ratios(model: GPT, idx: torch.Tensor) -> list[list[float]]:
    """Per block, the RMS of what attention and the MLP add, relative to the stream they add to."""
    T = idx.shape[1]
    h = model.tok_emb(idx) + model.pos_emb(torch.arange(T, device=idx.device))

    def rms(t):
        return t.pow(2).mean().sqrt().item()

    out = []
    for block in model.blocks:
        a = block.attn(block.ln1(h))
        ra = rms(a) / rms(h)
        h = h + a
        m = block.mlp(block.ln2(h))
        out.append([round(ra, 3), round(rms(m) / rms(h), 3)])
        h = h + m
    return out


def _block_grad_norms(model: GPT, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    model.zero_grad(set_to_none=True)
    _, loss = model(x, y)
    loss.backward()
    norms = []
    for block in model.blocks:
        sq = sum(p.grad.pow(2).sum() for p in block.parameters() if p.grad is not None)
        norms.append(round(float(sq) ** 0.5, 5))
    model.zero_grad(set_to_none=True)
    return norms


def residual_study(
    runs: dict[str, list[str]],
    runs_dir: Path,
    data_dir: str | Path = "data",
    device: str | None = None,
) -> dict:
    """The same GPT trained with and without residual connections, at several depths.

    `runs` maps a label such as "6-res" or "6-nores" to its run names, one per seed. For the
    6-layer pair, it also measures position spread and per-block gradient norms at
    initialisation and after training (first seed), on one fixed batch of validation windows.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train, val, tok = load_shakespeare(data_dir)
    out: dict = {"runs": {}}
    for label, names in runs.items():
        seeds = []
        for name in names:
            ckpt = Path(runs_dir) / name / "model.pt"
            if not ckpt.exists():
                continue
            model, _ = load_gpt(ckpt, device)
            seeds.append(
                {
                    "run": name,
                    "seed": torch.load(ckpt, map_location="cpu")["config"]["seed"],
                    "train": round(full_split_loss(model, train, device), 4),
                    "val": round(full_split_loss(model, val, device), 4),
                }
            )
        if seeds:
            out["runs"][label] = {
                "n_layer": model.config.n_layer,
                "residual": model.config.residual,
                "seeds": seeds,
                "val": round(sum(r["val"] for r in seeds) / len(seeds), 4),
            }

    g = torch.Generator().manual_seed(0)
    starts = torch.randint(len(val) - 257, (16,), generator=g)
    x = torch.stack([val[s : s + 256] for s in starts]).to(device)
    y = torch.stack([val[s + 1 : s + 257] for s in starts]).to(device)
    probes = {}
    for res in (True, False):
        key = "res" if res else "nores"
        torch.manual_seed(0)
        fresh = GPT(GPTConfig(vocab_size=tok.vocab_size, residual=res, dropout=0.0))
        fresh = fresh.to(device).eval()
        with torch.no_grad():
            init_spread = _position_spread(fresh, x)
        probes[key] = {"init": {"spread": init_spread, "grad": _block_grad_norms(fresh, x, y)}}
        if res:
            probes[key]["init"]["update_ratio"] = _update_ratios(fresh, x)
        label = f"6-{key}"
        if label in out["runs"]:
            model, _ = load_gpt(Path(runs_dir) / runs[label][0] / "model.pt", device)
            with torch.no_grad():
                spread = _position_spread(model, x)
            probes[key]["trained"] = {"spread": spread, "grad": _block_grad_norms(model, x, y)}
    out["probes"] = probes
    return out
