"""Synthetic-only tests. Keep the public frozen design fixed under all per-row controls."""

from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pytest
import torch

from chain_pointer.reader import Pair, Prediction
from chain_pointer.receipts import synthetic_reader
from layout_transfer.score import Readout
from evidence_guard import fixtures as f, fresh, gate, layout, replay


def test_rule_uses_frequency_by_destination_only():
    visible = torch.tensor([[2, 2, 7, 9, 8]]).expand(6, -1)
    proposal = torch.tensor(
        [[6, 6, 6, 6], [6, 6, 2, 6], [6, 6, 2, 2], [2, 2, 2, 6], [2, 7, 9, 8], [6, 6, -1, 6]]
    )
    d = gate.decide(visible, proposal)
    assert d.visible_count.tolist() == [0, 1, 2, 3, 4, 0]
    assert d.accepted.tolist() == [True, True, True, False, False, False]
    assert gate.decide(visible, proposal, "any_visible").accepted.tolist() == [True] + 5 * [False]
    assert gate.decide(visible, proposal, "complete").accepted.tolist() == 5 * [True] + [False]


@pytest.mark.parametrize("slots", [1, 2, 3, 4, 5, 7, 11])
def test_no_given_width_or_absolute_token_preference(slots):
    rng = np.random.default_rng(307)
    q = torch.from_numpy(rng.integers(0, 20, (64, 13)))
    x = torch.from_numpy(rng.integers(-1, 20, (64, slots)))
    for mode in gate.RULES:
        before = gate.decide(q, x, mode)
        after = gate.decide(q.flip(1) * 7 + 5, torch.where(x >= 0, x * 7 + 5, -1).flip(1), mode)
        assert fresh._same(before, after)
        assert fresh._same(
            before,
            [
                torch.cat(
                    [
                        gate.decide(a, b, mode)[i]
                        for a, b in zip(q.split(9), x.split(9), strict=True)
                    ]
                )
                for i in range(3)
            ],
        )
        for n, (query, ids) in enumerate(zip(q.tolist(), x.tolist(), strict=True)):
            observed = sum(v in query for v in ids)
            allowed = (
                mode == "complete"
                or (mode == "majority" and observed <= slots // 2)
                or observed == 0
            )
            assert bool(before.accepted[n]) == (min(ids) >= 0 and allowed)


@pytest.mark.parametrize("bad", ["negative", "lower", "float", "short", "empty", "mode", "flat"])
def test_malformed(bad):
    q = torch.ones(2, 16, dtype=torch.long)
    x = torch.zeros(2, 3, dtype=torch.long)
    if bad == "negative":
        q[0, 0] = -1
    if bad == "lower":
        x[0, 0] = -2
    if bad == "float":
        x = x.float()
    if bad == "short":
        x = x[:1]
    if bad == "empty":
        x = x[:, :0]
    if bad == "flat":
        q = q.flatten()
    with pytest.raises(ValueError):
        gate.decide(q, x, "mystery" if bad == "mode" else "majority")


def _mass():
    ids = torch.arange(32).reshape(1, 2, 16).expand(3, -1, -1).clone()
    q = torch.arange(16).expand(3, -1).clone()
    q[1:,] = q[1:] + 100
    pair = Pair(q, ids, torch.tensor([[9, 12]]).expand(3, 2))
    address = torch.zeros(3, 6, 32)
    slots = torch.tensor([False, True, True, False, True, False])
    address[:, slots, :3] = 0.9 * torch.eye(3)
    address[2, 2, 1] = 0.1
    return pair, Prediction(address), slots


def test_accepted_distribution_and_fallback_preserved():
    pair, p, slots = _mass()
    original = p.address.clone()
    gated, result = gate.veto(pair, p, slots)
    assert torch.equal(original, p.address)
    assert result.accepted.tolist() == [False, True, False]
    assert torch.equal(gated.address[1], p.address[1])
    assert (gated.fallback[[0, 2]] == 1).all()
    assert torch.equal(gated.top(pair)[1], p.top(pair)[1])
    assert (gated.top(pair)[[0, 2]] == -1).all()


@pytest.mark.parametrize("bad", ["over", "negative", "nan", "outside", "slot", "shape", "hidden"])
def test_invalid_distribution(bad):
    pair, p, slots = _mass()
    if bad == "over":
        p.address[0, 1, 0] = 1.1
    if bad == "negative":
        p.address[0, 1, 0] = -0.1
    if bad == "nan":
        p.address[0, 1, 0] = float("nan")
    if bad == "outside":
        pair.tokens[1, 0, 1] = -1
    if bad == "slot":
        slots = slots.long()
    if bad == "shape":
        slots = slots[:-1]
    if bad == "hidden":
        p.address[0, 0, 2] = 0.2
    with pytest.raises(ValueError):
        gate.veto(pair, p, slots)


def test_layout_not_generation_and_fixed_support():
    prefix = np.stack(
        [
            np.r_[[17, 19, 22, 3], np.arange(12), np.arange(32, 64), np.arange(16, 32)],
            np.r_[np.arange(48), np.arange(16, 32)],
        ]
    )
    pages = np.array([[0, -1], [0, 1]])
    used = pages >= 0
    ids = np.array([[17, 19, 22, 3], [4, 0, 8, 1]])
    source = Readout(pages, ids, used)
    arms = layout.address_controls(prefix, source)
    assert np.array_equal(arms["majority"].address[0], np.full(4, -1))
    assert np.array_equal(arms["majority"].address[1], ids[1])
    for r in arms.values():
        assert np.array_equal(r.pages, pages) and np.array_equal(r.used, used)
        assert r.initial is None and r.generated is None
    with pytest.raises(ValueError):
        layout.address_controls(prefix, Readout(pages, ids, used, ids[:, 0], ids))


@pytest.mark.parametrize("seed", f.SEEDS)
def test_observational_twins_and_hidden_requirement(seed):
    rows = f.samples(seed, 24)
    assert len(rows) == 22
    net = synthetic_reader()
    for count in f.REUSE:
        a, b = rows["valid_shared_" + str(count)], rows["missing_shared_" + str(count)]
        assert fresh._same(a.pair, b.pair) and (b.gold == -1).all()
        assert (gate.decide(a.pair.visible, a.gold).visible_count == count).all()
        ids1, ids2 = [net(p).top(p) for p in (a.pair, b.pair)]
        assert torch.equal(ids1, ids2)
        # The histories share a contiguous prefix with the query ending just before V.
        for q, history, v in zip(a.pair.visible, a.pair.tokens, a.gold, strict=True):
            spans = history.unfold(1, len(v), 1)
            matches = (spans == v).all(-1).nonzero()
            assert len(matches) == 1
            j, end = matches[0]
            pairs = (q[:-1] == history[j, end - 1]).nonzero()
            assert len(pairs) == 1 and q[pairs[0] + 1] != v[0]
    for name in ("revision", "stale_first", "indirect"):
        a, b = rows[name], rows[name + "_swap_age"]
        assert fresh._same(a.pair[:2], b.pair[:2])
        assert torch.equal(a.pair.positions.flip(1), b.pair.positions)
        assert torch.equal(a.gold if name == "indirect" else a.stale, b.gold)


def test_effect_draws_agree_with_literal_average():
    n = 6
    rng = np.random.default_rng(109)
    ids = rng.integers(n, size=(150, n))
    counts = np.stack([np.bincount(row, minlength=n) for row in ids])
    a = torch.tensor([True, False, False, True, False, True])
    b = torch.tensor([False, False, True, True, True, True])
    delta = a.int().numpy() - b.int().numpy()
    change = fresh._effect(a, b, counts)
    assert change["delta"] == pytest.approx(float(delta.mean()))
    assert change["ci95"] == pytest.approx(np.quantile(delta[ids].mean(1), [0.025, 0.975]))


def test_registered_evidence_and_fresh_replay():
    raw = (Path(__file__).parents[1] / "evidence/cpu.json").read_bytes()
    assert (
        sha256(raw).hexdigest()
        == "0c5911b831298fc15eaa2d3dacd4a5b8ebf4da8da9e221f8831da7f033a81aee"
    )
    report = json.loads(raw)
    assert report["sources"] == replay.source()
    assert not report["fit"] and not report["generation"] and not report["checkpoint"]
    assert fresh.measure(synthetic_reader()) == report["fresh"]
    for measurement in report["layout"]["methods"].values():
        assert not measurement["generation"]
        for value in measurement["conditions"].values():
            assert value["cases"] == 720
            total = value["counts"]
            assert total["full"] + total["partial"] + total["abstain"] == 720
