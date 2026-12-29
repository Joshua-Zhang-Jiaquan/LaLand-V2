"""Generated native losses, including cases where logits would overflow naive exp."""

import math
import numpy as np
import pytest

from selector_stability.bounds import bound, capacity


def realized(m, a, loss):
    # Independent probability-space reference whenever exp(-loss) is representable.
    p = np.exp(-loss)
    return np.log(p) - np.log((1 - m / 2) * p + a / 2)


def test_known_logits_randomized_and_complementarity():
    rng = np.random.default_rng(672834)
    for _ in range(500):
        m = rng.random(32)
        a = m * rng.random(32) * (rng.random(32) > 0.6)
        l = rng.exponential(7, 32)
        keep = rng.random(32) < rng.random()
        d = realized(m, a, l)
        z = bound(m, a, keep, d.sum(), l.sum())
        other = bound(m, a, ~keep, d.sum(), l.sum())
        truth = d[keep].sum()
        assert z.lower - 1e-10 <= truth <= z.upper + 1e-10
        assert z.lower + other.upper == pytest.approx(d.sum())
        assert z.upper + other.lower == pytest.approx(d.sum())
        assert z.miss_penalty == pytest.approx(d[keep & (a == 0)].sum())
        # Releasing information on the native loss budget cannot tighten a valid bound.
        broad = bound(m, a, keep, d.sum(), l.sum() + 100)
        assert broad.lower <= z.lower + 1e-10
        assert broad.upper >= z.upper - 1e-10
        # Splitting into smaller receipt groups can only tighten the interval.
        pieces = [
            bound(m[idx], a[idx], keep[idx], d[idx].sum(), l[idx].sum())
            for idx in (slice(16), slice(16, None))
        ]
        assert z.lower <= sum(k.lower for k in pieces) + 1e-10
        assert z.upper >= sum(k.upper for k in pieces) - 1e-10


def test_native_full_and_only_one_supported_group_are_exact():
    m, a, loss = (np.array(v) for v in ([0.7, 0.2, 1.0], [0.5, 0.0, 0.0], [10, 4, 1]))
    d = realized(m, a, loss)
    for k in range(8):
        keep = np.array([bool(k & (1 << j)) for j in range(3)])
        result = bound(m, a, keep, d.sum(), loss.sum())
        assert result.lower == pytest.approx(result.upper)
        assert result.lower == pytest.approx(d[keep].sum())


def test_why_a_document_mean_is_insufficient():
    m, a, keep = np.ones(2), np.ones(2), np.array([True, False])
    x = realized(m, a, np.array([0.0, 30.0]))
    y = realized(m, a, np.array([30.0, 0.0]))
    assert x.sum() == y.sum() and x[0] != y[0]
    b = bound(m, a, keep, x.sum(), 30.0)
    assert b.lower == pytest.approx(y[0]) and b.upper == pytest.approx(x[0])


def test_extreme_logits_tiny_support_and_boundary_masses():
    tiny = 1e-310
    m, a = np.array([1.0, 0.0, 1.0, 1.0]), np.array([tiny, 0.0, 0.0, 1.0])
    delta = np.array([math.log(2) - math.log(tiny) - 100000.0, 0.0, math.log(2), 0.0])
    b = bound(m, a, [True, True, False, False], delta.sum(), 100000.0)
    assert math.isfinite(b.lower) and math.isfinite(b.upper)
    assert b.lower == pytest.approx(delta[0])
    assert b.upper < 1 and b.upper >= b.lower
    assert capacity(np.array([]), 100) == capacity(np.array([-0.7]), 0) == 0
    assert capacity(np.log([0.01]), 7.0) < capacity(np.log([0.1]), 7.0)


@pytest.mark.parametrize(
    "m,a,keep,d,l",
    [
        ([1], [1.1], [True], 0, 0),
        ([1.1], [0], [True], 0, 0),
        ([1], [float("nan")], [True], 0, 0),
        ([1], [0], [1], 0, 0),
        ([1], [1], [True], 1.0, 0),
        ([1], [1], [True], -2.0, 1),
        ([1], [0], [True], 0.0, 1),
        ([1], [1], [True], 0, float("inf")),
        ([0], [0], [True], 0, -1),
        ([1], [1], [True], float("nan"), 0),
    ],
)
def test_invalid_inputs(m, a, keep, d, l):
    with pytest.raises(ValueError):
        bound(m, a, keep, d, l)
