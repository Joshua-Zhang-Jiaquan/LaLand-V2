"""Synthetic invariance, masking, and exact recovery of an affine decision."""

import pytest
import torch
from chain_pointer.reader import Pair
from chain_transfer import selector as s


def example():
    v = torch.arange(16).expand(4, -1)
    p = torch.stack((v, v.roll(3, 1)), 1).clone()
    p[1, 1] += 18
    p[2, 0] += 57
    p[3, 1] = -1
    return Pair(v, p, torch.tensor([[5, 7], [9, 2], [1, 3], [2, -1]]))


def test_feature_counts_and_relabeling():
    q = example()
    x = s.features(q)
    assert list(x.shape) == [4, 16]
    assert x[0, :5].tolist() == [16, 15, 14, 13, 16]
    assert x[0, 9] == 13
    assert x[1, 5:15].sum() == 0
    assert x[3, 5:15].sum() == 0
    masked = lambda t: torch.where(t < 0, t, 19001 + 267 * t)
    assert torch.equal(x, s.features(Pair(*(masked(t) for t in q))))


def test_affine_fit_and_no_input_mutation():
    q = example()
    x = s.features(q)
    yes = torch.tensor([True, False, True, False])
    weights = s.fit(x, yes, ~yes)
    out, chosen = s.apply(q, weights)
    assert torch.equal(chosen, yes)
    assert torch.equal(q.tokens[1, 1], example().tokens[1, 1])
    assert torch.equal(out.tokens[chosen], q.tokens[chosen])
    assert torch.all(out.tokens[~chosen, 1] == -1)
    assert torch.all(out.positions[~chosen, 1] == -1)
    assert torch.equal(q.tokens[:, 0], out.tokens[:, 0])
    # Rows where both experts agree must have no effect.
    more = s.fit(torch.cat((x, x*3)), torch.cat((yes, yes)), torch.cat((~yes, yes)))
    assert torch.equal(weights, more)


def test_missing_or_ambiguous_companions_and_bad_inputs():
    q = example()
    z = torch.zeros(s.FEATURES + 1, dtype=torch.float64)
    assert not bool(s.apply(q, z)[1].any())
    z[0] = 1.
    assert not bool(s.apply(q, z)[1][-1])
    z[2] = torch.inf
    with pytest.raises(ValueError):
        s.apply(q, z)
    y = torch.zeros(4, dtype=torch.bool)
    with pytest.raises(ValueError):
        s.fit(s.features(q), y, y)
    with pytest.raises(ValueError):
        s.fit(s.features(q), y, ~y)
