"""Synthetic control tests. No private examples or learned parameters."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest
import torch

from guarded_counts import packets, score
from prefix_counts import address, stream
from signature_gate import summary


def sample():
    ids = torch.full((1, 32), -1, dtype=torch.long)
    ids[0, :4] = torch.tensor([1, 1, 2, 3])
    w = torch.zeros((1, 4, 32), dtype=torch.float64)
    w[0, :, :4] = torch.tensor(
        [
            [0.27, 0.29, 0.30, 0.14],
            [0.06, 0.04, 0.77, 0.13],
            [0.14, 0.11, 0.2, 0.05],
            [0.125, 0.125, 0.25, 0],
        ],
        dtype=w.dtype,
    )
    fallback = torch.tensor([[0.14, 0.0, 0.6, 0.2]])
    original = address.propose(ids, w, fallback)
    real = torch.zeros_like(ids)
    real[0, :4] = torch.tensor([23, 23, 0, 7])
    shuffled = real.clone()
    shuffled[0, :4] = torch.tensor([0, 0, 23, 7])
    return NS(weights=w, ids=ids, fallback=fallback, original=original, real=real, control=shuffled)


def test_slot_reversion_and_guarded_shuffle():
    z = sample()
    x, n = score.variants(z, audit=True)
    assert z.original.tolist() == [[1, 2, -1, -1]]
    assert address.propose(z.ids, x["raw"], z.fallback).tolist() == [[2, 2, -1, 2]]
    assert n["guarded"] == 2 and n["shuffle"] == 2
    assert torch.equal(x["guarded"][:, [0, 3]], z.weights[:, [0, 3]])
    assert torch.equal(x["guarded"][:, [1, 2]], x["raw"][:, [1, 2]])
    assert not torch.equal(x["guarded"][:, 2], z.weights[:, 2])
    assert not torch.equal(x["shuffle"], x["guarded"])
    assert torch.equal(address.propose(z.ids, x["shuffle"], z.fallback), z.original)


def test_two_pages_change_together():
    z = sample()
    z.ids[0, 16] = 3
    z.ids[0, 17] = 4
    z.weights *= 0.9
    z.weights[..., 16:18] = 0.001
    z.real[:, 16] = 7
    z.original = address.propose(z.ids, z.weights, z.fallback)
    raw = address.tilt(z.weights, z.real, -1)
    restored, n = score.restore(z, raw)
    assert n >= 1 and not torch.equal(raw[0, 0, 16:], z.weights[0, 0, 16:])
    assert torch.equal(restored[0, 0], z.weights[0, 0])
    torch.testing.assert_close(
        restored.unflatten(-1, (2, 16)).sum(-1), z.weights.unflatten(-1, (2, 16)).sum(-1)
    )


def test_empty_all_abstain():
    z = sample()
    z.weights.zero_()
    z.ids.fill_(-1)
    z.original.fill_(-1)
    x, n = score.variants(z, audit=True)
    assert not any(n.values())
    assert all(t.count_nonzero() == 0 for t in x.values())


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), 0.1])
def test_invalid_mass_or_new_support(bad):
    z = sample()
    raw = z.weights.clone()
    raw[0, 3, 10] = bad
    with pytest.raises(ValueError):
        score.restore(z, raw)


def test_wrong_reference():
    z = sample()
    z.original[0, 2] = 9
    with pytest.raises(ValueError):
        score.restore(z, z.weights)


def test_no_label_input():
    from inspect import signature

    assert tuple(signature(score.variants).parameters) == ("block", "audit")
    assert tuple(signature(score.restore).parameters) == ("block", "candidate")


def test_domain_of_provider():
    packets.approved()
    for role in ("dev", "screen", "fit", "out", "cal", "confirmation", "test", 0, None):
        with pytest.raises(ValueError):
            packets.stream_for(role)
    original = stream.ordinary.__globals__["packets"]
    for role in packets.ROLES:
        adapter = packets.stream_for(role)
        assert stream.ordinary.__globals__["packets"] is original
        assert adapter.ordinary is not stream.ordinary
        with patch.object(packets, "load", return_value=([], [])) as capture:
            with pytest.raises(ValueError, match="population"):
                list(adapter.ordinary(12, "out", 34))
            capture.assert_called_once_with(12, role, 34)


@pytest.mark.parametrize("field", ["row", "doc", "hash", "prefix"])
def test_reject_any_overlap(field):
    groups = {
        r: dict(row=set(range(4096 * i, 4096 * (i + 1))), doc={r}, hash={r}, prefix={r})
        for i, r in enumerate(("fit", "cal", "out", "first", "second"))
    }
    assert len(packets.disjoint(groups)["shared"]) == 10
    groups["first"][field] = groups["cal"][field]
    with pytest.raises(ValueError, match="overlap"):
        packets.disjoint(groups)


def test_task_totals_do_not_hide_exchanges():
    positive = summary.Answer("math", True, b"x", None, (False, False), True)
    negative = summary.Answer("math", True, b"y", None, (False, False), False)
    rows = {k: [positive, negative] for k in score.ARMS}
    rows["raw"].reverse()
    result = score.group(rows, lambda t: True)
    assert result["vs_native"]["raw"] == {"wins": 1, "losses": 1}
    rows["shuffle"].reverse()
    with pytest.raises(ValueError, match="individual"):
        score.group(rows, lambda t: True)


def test_four_strict_limits():
    results = {
        r: {
            "ordinary": {"paired": {k: {"interval95": [-0.5, -0.1]} for k in ("native", "shuffle")}}
        }
        for r in packets.ROLES
    }
    assert score.favorable(results)
    results["second"]["ordinary"]["paired"]["shuffle"]["interval95"][1] = 0.0
    assert not score.favorable(results)
    del results["first"]
    with pytest.raises(ValueError):
        score.favorable(results)


def test_inactive_must_match_before_intervals():
    scores = {k: np.ones((3072, 2)) for k in ("fallback", *score.ARMS)}
    scores["raw"][123, 1] = 2
    with pytest.raises(ValueError, match="populations"):
        score.ordinary_report(scores, {})
