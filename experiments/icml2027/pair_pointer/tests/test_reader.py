"""No real inputs required. All labels are isolated in the synthetic fixture or loss."""

import json
from pathlib import Path

import pytest
import torch

from chain_pointer.reader import Pair, likelihood, read_prefix
from chain_pointer.receipts import STATE, fingerprint
from pair_pointer import Companion, frozen_reader
from pair_pointer.fit import fit
from pair_pointer.fixtures import make
from pair_pointer.panel import first_only, measure, paired
from pair_pointer.reader import alignment
from pair_pointer.receipts import MODEL_SHA256


def test_frozen_source_and_adjustment():
    expected = torch.get_rng_state()
    m = frozen_reader()
    assert torch.equal(torch.get_rng_state(), expected)
    assert fingerprint(m) == MODEL_SHA256 and fingerprint(m.source) == STATE
    assert not m.training and not m.source.training
    assert sum(x.numel() for x in m.parameters()) == 1060
    assert not any(x.requires_grad for x in m.parameters())
    assert all(x.device.type == "cpu" and x.dtype == torch.float32 for x in m.parameters())


@pytest.mark.parametrize("mode", ["mixture", "update", "tail", "chain_tail", "competing", "nested"])
def test_relabeling_validity_and_ablations(mode):
    m = frozen_reader()
    pair = make(83431, mode, test=True, rows=48).pair
    remapped = Pair(500000 - pair.visible * 2, 500000 - pair.tokens * 2, 3 * pair.positions + 232)
    assert torch.equal(m(remapped).address, m(pair).address)
    alternate = pair._replace(positions=pair.positions.flip(1))
    assert torch.equal(m(pair, no_age=True).address, m(alternate, no_age=True).address)
    original = m(pair, no_rank=True)
    reverse = m(pair.reverse(), no_rank=True)
    torch.testing.assert_close(
        original.address,
        reverse.address.unflatten(-1, (2, 16)).flip(-2).flatten(-2),
        rtol=2e-6,
        atol=2e-7,
    )
    assert torch.equal(original.top(pair), reverse.top(pair.reverse()))
    assert original.address[:, 4:].count_nonzero() == 0
    assert (original.address.sum(-1) <= 1 + 1e-6).all()


def test_alignment_both_axes_match_scalar_runs():
    g = torch.Generator().manual_seed(701)
    hits = torch.randint(2, (3, 2, 16, 16), generator=g, dtype=torch.bool)
    expected = torch.zeros_like(hits, dtype=torch.float32)
    for b, p, i, j in torch.nonzero(hits).tolist():
        for k in range(min(i, j) + 1):
            if not hits[b, p, i - k, j - k]:
                break
            expected[b, p, i, j] += 1
    lengths, visible = alignment(hits)
    assert torch.equal(lengths, expected.amax(-1))
    assert torch.equal(visible, expected.amax(-2))


def test_finite_differences_and_frozen_base():
    model = Companion()
    g = torch.Generator().manual_seed(8910)
    params = [(k, v) for k, v in model.named_parameters() if v.requires_grad]
    assert sum(p.numel() for k, p in params) == 30
    with torch.no_grad():
        for _, p in params:
            p.add_(torch.randn(p.shape, generator=g) * 0.2)
    examples = make(742111, rows=96)

    def ce():
        mass = likelihood(model(examples.pair), examples.pair, examples.gold)
        return -mass.double().clamp_min(1e-24).log().mean()

    ce().backward()
    assert all(p.grad is None for p in model.source.parameters())
    eps = 2e-3
    with torch.no_grad():
        for key, p in params:
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0, key
            d = torch.randn(p.shape, generator=g)
            d = d / d.norm()
            original = p.clone()
            p.copy_(original + eps * d)
            high = ce()
            p.copy_(original - eps * d)
            low = ce()
            p.copy_(original)
            torch.testing.assert_close(
                (high - low) / (2 * eps), (d * p.grad).sum().double(), rtol=4e-3, atol=8e-5, msg=key
            )


def test_no_unselected_or_invalid_page_information():
    m = frozen_reader()
    pair = make(182711, "chain_tail", rows=1).pair
    x = torch.zeros((1, 524288), dtype=torch.long)
    p = x.view(1, -1, 16)
    ids = torch.tensor([[7, p.size(1) - 2]])
    if pair.positions[0, 0] > pair.positions[0, 1]:
        ids = ids.flip(1)
    p[0, ids[0]] = pair.tokens[0]
    p[0, -1] = pair.visible[0]
    expected = m(pair)
    assert torch.equal(m(read_prefix(x, ids)).address, expected.address)
    x[:, 256:-128] = 11
    assert torch.equal(m(read_prefix(x, ids)).address, expected.address)
    left = first_only(pair)
    masked = left._replace(tokens=pair.tokens)
    assert torch.equal(m(left).address, m(masked).address)
    absent = left._replace(positions=torch.full_like(ids, -1))
    assert not m(absent).address.count_nonzero()
    with pytest.raises(ValueError):
        read_prefix(x, torch.tensor([[0, p.size(1) - 1]]))


def test_counterfactual_fixtures_hold_sources_constant():
    stream = paired(820711, 48)
    original, alternate = stream["near"], stream["near_switch"]
    assert torch.equal(original.pair.tokens, alternate.pair.tokens)
    assert (original.gold != alternate.gold).all()
    assert ((original.pair.visible != alternate.pair.visible).sum(1) == 1).all()
    update, flipped = stream["update"], stream["update_age_flip"]
    assert torch.equal(update.pair.visible, flipped.pair.visible)
    assert torch.equal(update.pair.tokens, flipped.pair.tokens)
    assert torch.equal(update.stale, flipped.gold)


def test_replica_replay_and_training():
    path = Path(__file__).resolve().parents[1] / "evidence" / "cpu_0.json"
    expected = json.loads(path.read_text())
    m = frozen_reader()
    data = paired(expected["eval_seed"], expected["rows"])
    assert measure(m, data) == expected["models"]["paired"]
    smaller, curve = fit(808121, steps=36)
    assert curve["36"] < curve["1"]
    assert fingerprint(smaller.source) == STATE
