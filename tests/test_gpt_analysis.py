import torch
import torch.nn.functional as F

from minigpt.gpt_analysis import B64, _quantise, full_split_loss, trace
from minigpt.model import GPT, GPTConfig

V = 65


def tiny_gpt() -> GPT:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=V, block_size=16, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    return GPT(cfg).eval()


def test_trace_matches_the_model():
    model = tiny_gpt()
    idx = torch.randint(V, (2, 16))
    tr = trace(model, idx)
    logits = model.lm_head(model.ln_f(tr["resid"][-1]))
    torch.testing.assert_close(logits, model(idx)[0])
    for att in tr["att"]:
        torch.testing.assert_close(att.sum(-1), torch.ones(2, 2, 16))  # rows are distributions
        assert att.triu(1).abs().max() == 0  # nothing from the future


def test_full_split_loss_scores_every_position_once():
    model = tiny_gpt()
    data = torch.randint(V, (16 * 3 + 5,))  # three full windows and a short one
    expected = 0.0
    for s, e in [(0, 16), (16, 32), (32, 48), (48, 52)]:
        logits, _ = model(data[s:e][None])
        expected += F.cross_entropy(logits[0], data[s + 1 : e + 1], reduction="sum").item()
    assert abs(full_split_loss(model, data, "cpu") - expected / (len(data) - 1)) < 1e-5


def test_quantise_keeps_the_lower_triangle():
    w = torch.tensor([[1.0, 0.0], [0.25, 0.75]])
    assert _quantise(w) == B64[63] + B64[16] + B64[47]
