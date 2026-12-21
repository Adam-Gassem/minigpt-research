import tiktoken
import torch

from minigpt import hellaswag as hs


def test_render_masks_only_the_endings():
    enc = tiktoken.get_encoding("gpt2")
    ex = {
        "ctx": "A man is sitting on a roof.",
        "endings": ["He is", "he starts pulling up roofing", "x", "y z"],
        "label": 1,
    }
    tokens, mask, label = hs.render(ex, enc)
    n_ctx = len(enc.encode(ex["ctx"]))
    assert tokens.shape[0] == 4 and label == 1
    assert mask[:, :n_ctx].sum() == 0
    assert mask[1].sum() == len(enc.encode(" he starts pulling up roofing"))


class Oracle(torch.nn.Module):
    """Puts all probability on token 7: the ending made of 7s has the lowest loss."""

    def forward(self, idx):
        logits = torch.full((*idx.shape, 10), -10.0)
        logits[..., 7] = 10.0
        return logits, None


def test_predict_picks_the_lowest_mean_loss():
    tokens = torch.tensor([[1, 2, 3, 3], [1, 2, 7, 7], [1, 2, 4, 0], [1, 2, 5, 5]])
    mask = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 0], [0, 0, 1, 1]])
    assert hs.predict(Oracle(), tokens, mask) == 1
