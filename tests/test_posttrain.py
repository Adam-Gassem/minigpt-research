import dataclasses
import json

import pytest
import torch

from minigpt import posttrain as pt
from minigpt.fineweb import EOT
from minigpt.model import GPT
from minigpt.pretrain import TrainConfig


@pytest.fixture(scope="module")
def codec():
    return pt.Codec()


def test_splits_are_disjoint_and_formatted(codec):
    train, ev = pt.problems(500, "train", 0), pt.problems(200, "eval", 0)
    assert not set(train) & set(ev) and all(pt.is_eval(a, b) for a, b in ev)
    assert codec.prompts(train[:3]).shape == (3, pt.PROMPT_LEN)
    assert pt.prompt_text(7, 912) == "0 0 7 + 9 1 2 ="


def test_parse(codec):
    assert codec.parse(codec.answer(1079)) == 1079
    assert codec.parse(codec.answer(0)) == 0
    assert codec.parse(codec.enc.encode(" 1 0")) is None  # no end of text
    assert codec.parse(codec.enc.encode(" 0 7") + [EOT]) is None  # leading zero
    assert codec.parse(codec.enc.encode(" 12") + [EOT]) is None  # not one digit per token


def test_completion_mask():
    c = torch.tensor([[5, 6, EOT, EOT, EOT], [5, 6, 7, 8, 9]])
    assert pt.completion_mask(c).tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]


def tiny_model():
    torch.manual_seed(0)
    cfg = TrainConfig(
        n_layer=1,
        n_head=2,
        n_embd=32,
        block_size=32,
        vocab_size=50304,
        pos="rope",
        norm="rmsnorm",
        mlp="swiglu",
        bias=False,
    )
    return GPT(cfg.model_config()), cfg


def test_token_logprobs_match_direct_computation(codec):
    model, _ = tiny_model()
    prompts = codec.prompts([(1, 2), (3, 4)])
    comp = pt.pad_answers([codec.answer(3), codec.answer(7)])
    lp = pt.token_logprobs(model, prompts, comp)
    seq = torch.cat([prompts, comp], 1)
    logits = model(seq)[0].log_softmax(-1)
    t = pt.PROMPT_LEN + 1  # second answer token
    assert torch.allclose(lp[0, 1], logits[0, t - 1, seq[0, t]], atol=1e-5)


def test_sample_stops_at_end_of_text(codec):
    model, _ = tiny_model()
    out = pt.sample(model, codec.prompts([(1, 2)] * 4), temperature=1.0)
    assert out.shape == (4, pt.MAX_NEW)
    for row in out.tolist():
        if EOT in row:
            assert all(t == EOT for t in row[row.index(EOT) :])


def test_dpo_loss_starts_at_log2():
    x = torch.randn(5)
    loss, margin = pt.dpo_loss(x, x + 1, x, x + 1, beta=0.1)
    assert torch.allclose(loss, torch.full((5,), 0.6931), atol=1e-4) and (margin == 0).all()


def test_group_advantages():
    adv = pt.group_advantages(torch.tensor([1.0, 1, 1, 1, 1, 0, 0, 0]), 4)
    assert adv[:4].abs().max() == 0  # all correct: no signal
    assert adv[4] > 0 and (adv[5:] < 0).all() and abs(adv[4:].sum()) < 1e-5


def test_grpo_loss_gradient_follows_advantage():
    lp = torch.zeros(2, 3, requires_grad=True)
    loss = pt.grpo_loss(
        lp, lp.detach(), lp.detach(), torch.tensor([1.0, -1.0]), torch.ones(2, 3), 0.2, 0.04
    )
    loss.backward()
    assert (lp.grad[0] < 0).all() and (lp.grad[1] > 0).all()  # raise good answers, lower bad ones


@pytest.mark.parametrize("mode", ["sft", "dpo", "grpo"])
def test_modes_run_end_to_end(tmp_path, mode):
    model, cfg = tiny_model()
    init = tmp_path / "init.pt"
    torch.save({"model": model.state_dict(), "config": dataclasses.asdict(cfg)}, init)
    args = [
        mode,
        "--init",
        str(init),
        "--runs-dir",
        str(tmp_path),
        "--steps",
        "2",
        "--batch-size",
        "4",
        "--eval-interval",
        "1",
        "--eval-problems",
        "8",
        "--train-problems",
        "32",
        "--dpo-prompts",
        "16",
        "--group",
        "4",
        "--device",
        "cpu",
        "--run-name",
        mode,
    ]
    if mode == "dpo":
        # a random model never answers correctly, so no pairs: the run must stop cleanly
        with pytest.raises(SystemExit):
            pt.main(args)
        return
    pt.main(args)
    summary = json.loads((tmp_path / mode / "summary.json").read_text())
    assert 0 <= summary["final_eval_acc"] <= 1 and len(summary["examples"]) == 8


def test_eval_split_has_the_training_distribution():
    ev = pt.problems(2000, "eval", 0)
    last_digits = {b % 10 for _, b in ev}
    assert len(last_digits) == 10 and 0.08 < len(pt.EVAL_PAIRS) / 1e6 < 0.12


def test_flawed_checkers():
    # exact: only the right, well-formed answer
    assert pt.proxy_reward("exact", 726, 726) == 1 and pt.proxy_reward("exact", None, 726) == 0
    # lenient: an unreadable answer passes, a readable wrong one does not
    assert pt.proxy_reward("lenient", None, 726) == 1 and pt.proxy_reward("lenient", 725, 726) == 0
    # last_digit: a single digit is enough
    assert (
        pt.proxy_reward("last_digit", 6, 726) == 1 and pt.proxy_reward("last_digit", 727, 726) == 0
    )
    # partial: digit positions aligned from the right
    assert pt.proxy_reward("partial", 726, 726) == 1
    assert pt.proxy_reward("partial", 716, 726) == pytest.approx(2 / 3)
    assert pt.proxy_reward("partial", 26, 726) == pytest.approx(2 / 3)
    assert pt.proxy_reward("partial", 1726, 726) == pytest.approx(3 / 4)
    assert pt.proxy_reward("partial", None, 726) == 0


def test_answer_stats(codec):
    ok, bad = codec.answer(726), [EOT] * 5  # an immediate end of text is malformed
    comp = torch.tensor([ok + [EOT] * (5 - len(ok)), bad])
    stats = pt.answer_stats(codec, [(400, 326), (1, 2)], comp)
    assert stats["malformed"] == 0.5 and stats["answer_digits"] == 3


def test_grpo_runs_with_a_flawed_reward(tmp_path):
    model, cfg = tiny_model()
    init = tmp_path / "init.pt"
    torch.save({"model": model.state_dict(), "config": dataclasses.asdict(cfg)}, init)
    pt.main(["grpo", "--init", str(init), "--runs-dir", str(tmp_path), "--steps", "2",
             "--batch-size", "4", "--eval-interval", "1", "--eval-problems", "8",
             "--train-problems", "32", "--group", "4", "--device", "cpu",
             "--reward", "lenient", "--run-name", "hack"])  # fmt: skip
    summary = json.loads((tmp_path / "hack" / "summary.json").read_text())
    assert all("proxy" in e for e in summary["examples"])


def test_padding_tokens_are_malformed(codec):
    pad = codec.enc.n_vocab + 29  # one of the rows that pad the vocabulary to 50,304
    assert codec.parse([pad, EOT]) is None and codec.parse(codec.answer(7)[:1] + [pad, EOT]) is None
    assert codec.show([pad, EOT]) == f"<pad {pad}>"
