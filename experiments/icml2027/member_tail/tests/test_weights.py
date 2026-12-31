import numpy as np
import pytest

from member_tail import analysis as a, panel as p


def test_boundaries_without_clipping():
    ids = [p.LIMIT - 1, p.LIMIT, p.TOTAL - 2 * p.LIMIT + 1]
    got = list(p.entries([{"take": n} for n in ids]))
    assert got == [(sum(ids[:2]) - p.WIDTH, sum(ids[:2])), (p.TOTAL - p.WIDTH, p.TOTAL)]
    with pytest.raises(ValueError):
        list(p.entries([{"take": p.TOTAL - 1}]))


def grouping():
    return [0, 1] + [i for i in range(2, 13) for _ in range(2)]


def test_strata_and_parent_clusters():
    w = a.weights(grouping())
    np.testing.assert_allclose(w.sum(1), 1)
    np.testing.assert_allclose(w[:, :2].sum(1), 2 / 24)
    np.testing.assert_array_equal(w[:, 2::2], w[:, 3::2])
    with pytest.raises(ValueError):
        a.weights([0] * 24)
    other = grouping()
    other[2] = 0
    with pytest.raises(ValueError):
        a.weights(other)


def test_arithmetic_and_sign_with_repeated_members():
    x = np.ones((24, 4, 2, 256), dtype=np.float64) * 4.0
    x[:, 1] -= 0.25
    x[:, 2] -= 0.125
    x[:, 3] -= 0.5
    metrics = a.contrasts(x)
    expected = {
        "context": 0.25,
        "address": 0.125,
        "fixed_pair": 0.125,
        "cued_gain": 0.25,
        "cued_context": 0.5,
    }
    for name, val in expected.items():
        assert (metrics["live_" + name] == val).all()
    w = a.weights(grouping())
    result = a.estimates(metrics, w)
    np.testing.assert_allclose(
        result["all"]["disabled_fixed_pair"]["ci95"], [0.125] * 2
    )
    assert result["first"]["disabled_context"]["positive"] == 24
    other = x.copy()
    other[:, 1] += 1.0
    effect = a.interaction(metrics, a.contrasts(other))
    for key in ("live_context", "live_full"):
        assert (effect[key] == 1.0).all()
    assert (effect["live_cued_gain"] == -1).all()


def test_language_is_weighted_by_members():
    x = np.zeros((24, 256), dtype=np.float64)
    x[:2, :] = 1
    item = a.estimates(dict(ms=x), a.weights(grouping()))["all"]["ms"]
    assert item["english"] == 1 and item["chinese"] == 0
    np.testing.assert_allclose(item["ci95"], [2 / 24] * 2)
    assert item["positive"] == 2 and item["tied"] == 22
