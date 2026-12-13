import math

import torch

from minigpt.analysis import nll, pair_counts


def test_pair_counts_counts_each_transition():
    ids = torch.tensor([0, 1, 0, 1, 2])
    c = pair_counts(ids, 3)
    assert c[0, 1] == 2 and c[1, 0] == 1 and c[1, 2] == 1
    assert c.sum() == len(ids) - 1


def test_nll_of_uniform_table_is_log_vocab():
    V = 5
    probs = torch.full((V, V), 1 / V)
    assert math.isclose(nll(probs, torch.randint(V, (100,))), math.log(V), rel_tol=1e-6)
