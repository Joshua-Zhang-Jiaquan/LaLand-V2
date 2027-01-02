"""Blinded synthetic checks for the Python postings and evidence oracles."""

import math

import numpy as np
import pytest

from passage_read.reference import Reference, verify


def opening(n=48):
    x = np.zeros((n, 256), np.uint32)
    x[:, 128:] = 100 + np.arange(n, dtype=np.uint32)[:, None]
    return x


def test_caps_frequency_and_weighted_histogram():
    x = opening()
    x[:6, :127] = 1
    x[0, 127] = 2
    x[0, 128:192] = 109
    x[0, 192:] = 105
    reader = Reference(x.ravel())
    x.fill(248069)  # The reference owns its snapshot.
    query = np.ones(128, np.int64)
    big = 1 << 20
    small = big // 6
    assert reader.read(query) == ((5, 4, 3, 2), (small,) * 4,
                                  ((102, .25), (103, .25), (104, .25), (105, .25)))
    query[-1] = 2
    total = big + 3 * small
    expected = ((0, 5, 4, 3), (big, small, small, small))
    blocks, scores, atoms = reader.read(query)
    assert (blocks, scores) == expected
    assert atoms == ((103, small / total), (104, small / total),
                     (105, (big // 2 + small) / total), (109, (big // 2) / total))
    assert all(type(x) is int for x in blocks + scores)
    assert all(type(i) is int and type(p) is float for i, p in atoms)
    assert reader.read(query, rotated=True) == expected + (
        ((124, big / total), (127, small / total), (128, small / total), (129, small / total)),)
    assert reader.read(query[::-1]) == (blocks, scores, atoms)


@pytest.mark.parametrize("n", [48, 1008])
def test_rotation_wrap_and_integer_range(n):
    x = opening(n)
    x[-1, :128] = np.arange(248070 - 128, 248070)
    q = x[-1, :128].astype(np.uint64)
    reader = Reference(x.ravel())
    assert reader.read(q) == ((n - 1,), (128 << 20,), ((n + 99, 1.),))
    assert reader.read(q, rotated=True) == ((n - 1,), (128 << 20,), ((n // 2 + 99, 1.),))
    q.fill(0)
    blocks, scores, _ = reader.read(q)
    assert blocks == tuple(range(n - 2, n - 6, -1))
    assert scores == ((1 << 20) // (n - 1),) * 4
    q.fill(100)  # A value-only ID must never be used as a key.
    assert reader.read(q) == reader.read(q, rotated=True) == ((), (), ())


def test_reject_bad_ids_and_shapes():
    x = opening().ravel()
    q = np.zeros(128, np.int32)
    reader = Reference(x)
    for f, a in ((Reference, x), (reader.read, q)):
        for bad in (a[:-1], a[None], a.tolist(), a.astype(np.float64),
                    np.full(a.shape, -1), np.full(a.shape, 248070), a.astype(bool)):
            with pytest.raises(ValueError):
                f(bad)
    with pytest.raises(ValueError):
        reader.read(q, rotated=1)


def online(safe, mass):
    # Independent sequential normalization of log posterior weights.
    rates = np.array([0., 1 / 128, 1 / 32, 1 / 8])
    weights = np.full(4, -math.log(4))
    losses = []
    with np.errstate(divide="ignore"):
        for x, h in zip(safe, mass):
            if h is None:
                losses.append(x)
                continue
            weights += np.logaddexp(np.log1p(-rates) - x, np.log(rates * h))
            logp = np.logaddexp.reduce(weights)
            losses.append(float(-logp))
            weights -= logp
    return tuple(losses)


def test_mixture_with_large_nll_and_empty_reads():
    safe = (1000., 1000., 1000., 2., 1., .01, 5., 8.) * 32
    mass = (None, 0., .0005, None, .2, 0., 1., .1) * 32
    actual = online(safe, mass)
    assert actual[0] == 1000. and actual[1] > 1000. and actual[2] < 20.
    drift = verify(safe, mass, actual)
    assert type(drift) is float and 0 <= drift < 1e-10
    assert verify(safe, (None,) * 256, safe) < 1e-10
    with pytest.raises(ValueError, match="loss drift"):
        verify(safe, mass, actual[:1] + (safe[1],) + actual[2:])
    # The per-token check catches offsets that cancel at the document end.
    with pytest.raises(ValueError, match="loss drift"):
        verify(safe, mass, (actual[0] + 1e-6, actual[1] - 1e-6) + actual[2:])


def test_regret_is_checked_independently_of_local_tolerance():
    safe, mass = (5.,) * 256, (1.,) * 256
    actual = online(safe, mass)
    assert verify(safe, mass, actual) < 1e-10
    with pytest.raises(ValueError, match="regret"):
        verify(safe, mass, tuple(x + 5e-10 for x in actual))


def test_verify_rejects_bad_inputs():
    valid = (0.,) * 256
    for bad in (valid[1:], list(valid), (None,) * 256, (float("inf"),) * 256, (1,) * 256):
        with pytest.raises(ValueError):
            verify(bad, valid, valid)
    for h in (-.01, 1.01, math.nan, True):
        with pytest.raises(ValueError):
            verify(valid, (h,) * 256, valid)
    with pytest.raises(ValueError):
        verify(valid, valid, (math.nan,) * 256)


def test_all_256_queries_have_no_cross_query_state():
    # Every block has a unique key and one shared with seven other blocks.
    # A shared key can contribute only on the second half of the opening.
    x = opening()
    for b in range(48):
        x[b, :64] = b
        x[b, 64:128] = 60 + b % 6
    reader = Reference(x.ravel())
    rng = np.random.default_rng(29)
    for t in range(256):
        q = rng.integers(0, 66, size=128, dtype=np.int32)
        q[8:] = q[0]
        distinct = set(q.tolist())
        votes = [((b in distinct) << 20) + ((b >= 24 and 60 + b % 6 in distinct) << 17)
                 for b in range(48)]
        top = sorted(((v, b) for b, v in enumerate(votes) if v), reverse=True)[:4]
        total = sum(v for v, _ in top)
        offset = 24 * (t % 2)
        atoms = tuple(sorted((100 + (b + offset) % 48, v / total) for v, b in top))
        assert reader.read(q, rotated=bool(t % 2)) == (
            tuple(b for _, b in top), tuple(v for v, _ in top), atoms)
