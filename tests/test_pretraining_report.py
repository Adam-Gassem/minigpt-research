import json

from minigpt.model import GPT
from minigpt.pretrain import TrainConfig
from minigpt.pretraining_report import param_breakdown, run_log


def test_param_breakdown_adds_up_to_the_real_model():
    for overrides in ({}, dict(pos="rope", norm="rmsnorm", mlp="swiglu")):
        cfg = TrainConfig(n_layer=2, n_head=2, n_embd=64, block_size=32, vocab_size=128, bias=False,
                          **overrides)  # fmt: skip
        p = param_breakdown(cfg)
        real = sum(t.numel() for t in GPT(cfg.model_config()).parameters())
        assert p["total"] == real
        assert p["tok_emb"] + p["pos_emb"] + p["attn"] + p["mlp"] + p["norms"] == real
        assert p["non_embedding"] == real - p["tok_emb"] - p["pos_emb"]


def test_run_log_skips_unfinished_runs(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"lr": 1e-3}))
    assert run_log(tmp_path) is None
