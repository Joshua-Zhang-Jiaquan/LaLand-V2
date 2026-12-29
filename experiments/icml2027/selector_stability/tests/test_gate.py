"""Generated examples, with no dependencies on any private receipt or trained selector."""

import pytest
import torch

from chain_pointer.fixtures import batch
from chain_pointer.receipts import synthetic_reader
from chain_pointer.reader import Pair, N
from evidence_guard.fixtures import conflict
from selector_stability.gate import Gates, erased_votes, RULES


def test_exact_serial_erasure_replay_and_immutability():
    net, gates = synthetic_reader(), Gates()
    pair = batch(3731, "chain", rows=10).pair
    before = Pair(*(t.clone() for t in pair))
    top = net(pair).top(pair)[:, :4]
    out = gates.decisions(net, pair, pair, top)
    for j in range(N):
        visible = pair.visible.clone()
        visible[:, j] = 300000 + j
        altered = pair._replace(visible=visible)
        assert torch.equal(net(altered).top(altered)[:, :4], out.votes[:, j])
    assert all(torch.equal(x, y) for x, y in zip(before, pair, strict=True))
    assert torch.equal(
        out.keep["stable"], (top >= 0).all(1) & (out.votes == top[:, None]).all((1, 2))
    )
    assert not out.keep["native"].any() and out.keep["mixed"].all()
    for name in RULES[2:]:
        assert not (out.keep[name] & ~out.keep["complete"]).any()


def test_equal_id_mapping_and_subsetting():
    net, gates = synthetic_reader(), Gates()
    pair = batch(76653, "hard_mixture", rows=10).pair
    chosen = Pair(pair.visible, pair.tokens.clone(), pair.positions.clone())
    chosen.tokens[::2, 1] = -1
    chosen.positions[::2, 1] = -1

    def evaluate(p, q):
        top = net(q).top(q)[:, :4]
        return gates.decisions(net, p, q, top)

    def remap(x):
        return torch.where(x >= 0, x * 25 + 991, x)

    def rename(p):
        return Pair(remap(p.visible), remap(p.tokens), p.positions)

    a, b = evaluate(pair, chosen), evaluate(rename(pair), rename(chosen))
    assert torch.equal(remap(a.votes), b.votes)
    assert all(torch.equal(a.keep[k], b.keep[k]) for k in RULES)


def test_indistinguishable_and_holdout_negatives():
    _, present, absent = next(conflict(115763, 12))
    net, gates = synthetic_reader(), Gates()
    outcomes = []
    for sample in (present, absent):
        p = sample.pair
        outcomes.append(gates.decisions(net, p, p, net(p).top(p)[:, :4]))
    assert not torch.equal(present.gold, absent.gold)
    assert all(torch.equal(outcomes[0].keep[k], outcomes[1].keep[k]) for k in RULES)
    assert torch.equal(outcomes[0].votes, outcomes[1].votes)


def test_partial_proposal_invalid_support_and_no_fresh_token():
    net, gates = synthetic_reader(), Gates()
    sample = batch(3665, "direct", rows=4).pair
    top = net(sample).top(sample)[:, :4]
    partial = top.clone()
    partial[:, 2] = -1
    result = gates.decisions(net, sample, sample, partial)
    assert not any(result.keep[k].any() for k in RULES[2:])
    with pytest.raises(ValueError):
        gates.decisions(net, sample, sample.reverse(), top)
    bad = sample._replace(visible=sample.visible.clone())
    bad.visible[0, 1] = torch.iinfo(torch.long).max
    with pytest.raises(ValueError):
        erased_votes(net, bad, top)
    with pytest.raises(ValueError):
        erased_votes(net, sample, torch.full_like(top, 300000))
    with pytest.raises(ValueError):
        erased_votes(net.train(), sample, top)
