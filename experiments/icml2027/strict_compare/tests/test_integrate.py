"""Synthetic integration and paired decision boundaries, without external inputs."""

from collections import Counter

import numpy as np
import pytest

from strict_compare import run as r
from dual_history.run import State, stream


def test_boundaries():
    for field in (*r.QUANTITIES, "over_child", "over_static"):
        vals = {
            name: dict(ci95=[0.1, 0.5])
            for name in (*r.QUANTITIES, "over_child", "over_static")
        }
        table = dict(scores=dict(neural65=vals))
        assert r.criteria(table) == dict(joint=True, length_weighting=True)
        vals[field]["ci95"][0] = 0
        got = r.criteria(table)
        assert got["joint"] is (field not in r.QUANTITIES)
        assert got["length_weighting"] is False


def test_choice_crossing_edge_and_weak_tie():
    cut = 64
    for row, expected, ok in (
        ((), (), False),
        (((15, 7, 4),), (), False),
        (((90, 4, 5), (18, 9, 5)), ((90, 4, 5),), False),
        (((69, 5, 6),), ((69, 5, 6),), True),
        (((18, 9, 5),), ((18, 9, 5),), True),
    ):
        assert r.choice(row, r.dual.crop(row, cut), cut) == (expected, ok)


def test_all_recipient_and_neural_axes(monkeypatch):
    # Distinguish every stage, recipient, donor and neural width.
    data = np.arange(36 * 2).reshape(36, 2)
    bases = np.arange(2 * 36 * 2 * 2 * 256, dtype=float).reshape(2, 36, 2, 2, 256)

    def synthetic(ids, bases, order):
        expected = np.empty((*bases.shape[:-1], 2, 256))
        for i, pair in enumerate(ids):
            for j, seq in enumerate(pair):
                assert seq == 2 * i + j
                for s in range(2):
                    rows, values = stream(s, bases[:, i, j])
                    expected[:, i, j, :, s, :] = values
        return expected, expected.copy()

    def observe(seq, bases, full, stats):
        stats.update(targets=256)
        return bases + 0.25 * seq

    def fake(x, bases):
        assert State is r.strict.State
        return [], bases + 0.5 * x

    monkeypatch.setattr(r.dual, "stream", fake)
    monkeypatch.setattr(r.dual, "calculate", synthetic)
    monkeypatch.setattr(r, "verify_stream", observe)
    (child, dynamic, static), counts = r.calculate(data, bases, "generated")
    assert child.shape == dynamic.shape == static.shape == (2, 36, 2, 2, 2, 256)
    for direction in range(2):
        np.testing.assert_equal(child[..., direction, :], bases + 0.25 * direction)
        np.testing.assert_equal(dynamic[..., direction, :], bases + 0.5 * direction)
    assert counts["intact"]["targets"] == counts["exchanged"]["targets"] == 18432


def test_abstention_keeps_all_neural_losses():
    bases = np.linspace(0.1, 12, 1024).reshape(2, 2, 256)
    seq = np.zeros(r.c.LENGTH, dtype=np.int64)
    counts = Counter()
    actual = r.verify_stream(seq, bases, [()] * 256, counts)
    np.testing.assert_equal(actual, bases)
    assert counts["admitted"] == counts["changed"] == 0
    assert counts["recipients_without_vote_change"] == 1


def test_different_choice_rejected(monkeypatch):
    monkeypatch.setattr(r.strict, "select", lambda row, cut: ((), False))
    with pytest.raises(ValueError):
        r.choice(((23, 5, 7),), (), 64)
