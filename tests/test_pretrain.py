import math
from pathlib import Path

import pytest
import torch

from minigpt.model import GPT
from minigpt.pretrain import TrainConfig, evaluate, flops_per_token, load_config, parse_value

CONFIGS = Path(__file__).parent.parent / "configs" / "baseline"


def test_baseline_rows_each_change_one_component():
    rows = [load_config(CONFIGS / f"{name}.toml") for name in ("gpt2", "rope", "rmsnorm", "swiglu")]
    switches = [(c.pos, c.norm, c.mlp) for c in rows]
    assert switches == [
        ("learned", "layernorm", "gelu"),
        ("rope", "layernorm", "gelu"),
        ("rope", "rmsnorm", "gelu"),
        ("rope", "rmsnorm", "swiglu"),
    ]
    assert all(c.bias is False for c in rows)
    assert rows[3].run_name == "fineweb-swiglu-s0"


def test_overrides_and_unknown_keys(tmp_path):
    cfg = load_config(CONFIGS / "gpt2.toml", ["lr=1e-3", "token_budget=2e7", "seed=3"])
    assert cfg.lr == 1e-3 and cfg.token_budget == 20_000_000 and cfg.seed == 3
    assert cfg.run_name == "fineweb-gpt2-s3"
    assert parse_value("rope") == "rope" and parse_value("true") is True
    with pytest.raises(ValueError):
        load_config(CONFIGS / "gpt2.toml", ["n_layers=4"])  # typo of n_layer
    with pytest.raises(ValueError):
        load_config(None, ["lr"])


def test_steps_follow_the_token_budget():
    cfg = TrainConfig(token_budget=1_000_000, batch_size=8, micro_batch_size=2, block_size=1024)
    assert cfg.steps == 1_000_000 // (8 * 1024) and cfg.grad_accum == 4
    with pytest.raises(ValueError):
        _ = TrainConfig(batch_size=10, micro_batch_size=4).grad_accum


def tiny(**overrides):
    torch.manual_seed(0)
    small = dict(n_layer=2, n_head=2, n_embd=32, block_size=16, vocab_size=64, device="cpu")
    cfg = TrainConfig(**{**small, **overrides})
    return GPT(cfg.model_config()), cfg


def test_flops_count_matmul_weights_once():
    model, cfg = tiny()
    n = sum(p.numel() for p in model.parameters()) - model.pos_emb.weight.numel()
    assert flops_per_token(model, cfg) == 6 * n + 6 * 2 * 32 * 16


def test_evaluate_is_exact_bits_per_byte():
    model, cfg = tiny(micro_batch_size=3)  # 7 windows: the last batch is partial
    windows = torch.randint(64, (7, 17))
    bytes_per_token = torch.randint(1, 5, (64,))
    out = evaluate(model, windows, bytes_per_token, cfg)
    with torch.no_grad():
        logits, _ = model(windows[:, :-1])
        nats = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), windows[:, 1:].flatten(), reduction="sum"
        )
    n_bytes = bytes_per_token[windows[:, 1:]].sum()
    assert out["loss"] == pytest.approx(nats.item() / windows[:, 1:].numel(), rel=1e-5)
    assert out["bpb"] == pytest.approx(nats.item() / (n_bytes.item() * math.log(2)), rel=1e-5)
