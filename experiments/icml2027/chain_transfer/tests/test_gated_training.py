from types import SimpleNamespace

import numpy as np
import torch

from chain_transfer import gated_training as g
from chain_transfer import training as t


def trial():
    route = SimpleNamespace(lexical=(3, 1), protected=(3, 0))
    view = np.arange(96, dtype=np.uint32)
    feeds = {key: t.take(view, pair) for key, pair in t.positions(route, (0, 3)).items()}
    return feeds, np.array([33, 32, 31, -2]), "related", True, (0, 3)


def test_zero_selector_equals_first_and_positive_equals_both():
    net = t.synthetic_reader()
    rows = [trial(), trial()]
    w = torch.zeros(g.selector.FEATURES + 1, dtype=torch.float64)
    results = g.count(rows, net, w)
    assert not results["use_pair"].any()
    assert torch.equal(results["first"], results["gated"])
    assert results["tokens"].tolist() == [3, 3]
    w[0] = 1
    positive = g.count(rows, net, w)
    assert positive["use_pair"].all()
    assert torch.equal(positive["both"], positive["gated"])
    assert torch.equal(positive["either"], results["either"])


def test_correct_uses_only_active_columns():
    gold = torch.tensor([[3, 4, 2, -2], [3, 4, 2, 0]])
    top = torch.tensor([[3, 4, 2, 9], [3, 4, 2, 9]])
    assert g.correct(top, gold).tolist() == [True, False]
