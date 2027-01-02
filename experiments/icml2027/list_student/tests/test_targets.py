"""Generated causal and numerical checks for mass transfer. No fitted inputs."""

from math import exp, fsum, log

import numpy as np
import pytest

from list_projection import project
from list_projection.align import assemble, repeated_list
from list_student.targets import build
from sketch_law import Batch


def batch(lists, logs):
    ptr = np.cumsum([0] + list(map(len, lists)), dtype=np.int32)
    ids = np.array(sum(lists, []), np.int32)
    return Batch(ptr, ids, np.asarray(logs, np.float64), np.ones((len(ids), 1), np.float32))


def fixture(leaders=True):
    words = np.array([91, 7, 19, 51, 80], np.uint32)
    sizes = np.array([2, 2, 3, 4, 4, 5, 5], np.int32)
    lists = [[19, 7, 91], [51, 80], [19, 7], [], [80, 51, 91], [7], [19, 51, 7, 80, 91]]
    rng = np.random.default_rng(1528)
    scores = np.full((len(sizes), len(words)), -np.inf)
    q = np.zeros_like(scores)
    logs = []
    for i, k in enumerate(sizes):
        scores[i, :k] = np.log(.7 * rng.dirichlet(np.ones(k)))
        q[i, :k] = .68 * rng.dirichlet(np.ones(k))
        for w in lists[i]:
            col = np.flatnonzero(words[:k] == w)
            lp = scores[i, col[0]] if len(col) else log(.09)
            logs.append(lp if leaders else float(np.float32(lp)))
    scores = scores.astype(np.float32)
    missing = 1. - np.exp(scores.astype(np.float64)).sum(1)
    slots = np.tile(np.array([[0, -1]], np.int32), (len(sizes), 1))
    posterior = np.column_stack((1. - q.sum(1), q[:, 0], np.zeros(len(q)), q[:, 1:].sum(1)))
    q[:, 0] = 0.
    return (batch(lists, logs), words, sizes, *assemble(scores, sizes, missing, slots, posterior, q))


def grouped(b, ids, sizes, p, q, pn, qn):
    """Direct odds using Python scalars for ordinary (non-extreme) rows."""
    expected = np.zeros((3, len(b.words)))
    for i, size in enumerate(sizes):
        index = {x: j for j, x in enumerate(ids[:size])}
        s = slice(b.ptr[i], b.ptr[i+1])
        cols = [index.get(w) for w in b.words[s]]
        outside = set(range(size)) - set(cols)
        tp = fsum([pn[i]] + [p[i, j] for j in outside])
        tq = fsum([qn[i]] + [q[i, j] for j in outside])
        ratios = [1. if j is None else min(exp(12.), max(exp(-12.), (q[i, j]/p[i, j]) * (tp/tq)))
                  for j in cols]
        u = list(map(exp, b.logp[s]))
        rest = max(0., 1. - fsum(u))
        scale = max(1., fsum(u))
        u = [x / scale for x in u]
        weighted = [a*d for a, d in zip(u, ratios)]
        z = fsum([rest] + weighted)
        t = [v/z for v in weighted]
        a = t.copy()
        k = [j for j, col in enumerate(cols) if col is not None]
        if k:
            amount = fsum(t[j] for j in k)
            total = fsum(u[j] for j in k)
            for j in k:
                a[j] = u[j]/total * amount
        expected[:, s] = t, a, u
    return expected


@pytest.mark.parametrize("leaders", [True, False])
def test_prefix_admission_and_both_native_precisions(leaders):
    args = fixture(leaders)
    b, words, size, p, q, pn, qn = args
    mask = repeated_list(words, size, b.ptr, b.words)
    ref = project(p, q, pn, qn, mask)
    expected = grouped(*args)
    for x in (*args[1:], b.words, b.logp, b.ptr):
        x.setflags(write=False)
    out = build(*args)
    for j, a in enumerate((out.teacher, out.calibration, out.native)):
        assert a.shape == b.words.shape and a.dtype == np.float64 and not a.flags.writeable
        np.testing.assert_allclose(a, expected[j], rtol=2.e-14, atol=1.e-16)
        with pytest.raises(ValueError):
            a[0] = 0.
    info = out.diagnostics
    assert all(type(v) in (int, float) and np.isfinite(v) for v in info.values())
    assert info["known_named"] == mask.sum() and info["clipped"] == 0
    assert info["rows"] == b.n and info["candidates"] == len(b.words)
    assert max(info["max_mass_error"], info["max_K_error"]) < 1.e-15
    delta, mismatch = [], []
    for i, stop in enumerate(size):
        idx = {w: j for j, w in enumerate(words[:stop])}
        for a in range(b.ptr[i], b.ptr[i+1]):
            if b.words[a] in idx:
                j = idx[b.words[a]]
                delta.append(abs(out.teacher[a] - ref.known["C"][i, j]))
                mismatch.append(abs(b.logp[a] - log(p[i, j])))
            else:
                assert out.teacher[a] == out.calibration[a]
    assert info["max_C_change"] == pytest.approx(max(delta), abs=2.e-16)
    assert info["max_native_lp_error"] == pytest.approx(max(mismatch), abs=2.e-16)
    if leaders:
        assert 1.e-10 < max(delta) < 1.e-6 and max(mismatch) > 1.e-9
    else:
        assert max(delta) < 1.e-15
    # With no named repeat, both soft labels are bitwise equal to native.
    np.testing.assert_array_equal(out.teacher[3:5], out.native[3:5])
    np.testing.assert_array_equal(out.calibration[3:5], out.native[3:5])


def test_tiny_direct_tails_and_opposite_clipping():
    # Both complements computed as 1 - sum(K) would be zero.
    b = batch([[9, 7, 4]], [0., log(1.e-280), log(1.e-300)])
    args = (np.array([9, 7, 5]), np.array([3]), np.array([[1., 1.e-280, 1.e-300]]),
            np.array([[1., 1.e-250, 1.e-290]]), np.array([1.e-300]), np.array([1.e-290]))
    y = build(b, *args)
    assert y.diagnostics["clipped"] == 2
    np.testing.assert_allclose(y.teacher, [1., exp(24)*1.e-280, exp(12)*1.e-300],
                               rtol=1.e-13, atol=0.)
    np.testing.assert_allclose(y.calibration, [1., 1.e-280, exp(12)*1.e-300],
                               rtol=1.e-13, atol=0.)


def test_subnormal_k_and_zero_unseen_stay_supported():
    b = batch([[1, 3]], [-745., -999.])
    y = build(b, np.array([1]), np.array([1]), np.array([[np.nextafter(0., 1.)]]),
              np.array([[1.e-4]]), np.array([1.]), np.array([1.-1.e-4]))
    assert y.teacher[0] == y.calibration[0] > y.native[0] > 0.
    assert y.teacher[1] == y.calibration[1] == y.native[1] == 0.


def test_roundoff_and_empty_list():
    b = batch([[2, 1], []], [log(.4000001), log(.6)])
    args = (b, np.array([1]), np.array([1, 1]), np.array([[.6], [.6]]),
            np.array([[.2], [.2]]), np.array([.4, .4]) + 1.e-11, np.array([.8, .8]) - 1.e-11)
    y = build(*args)
    assert b._adjustment[0] > 0.
    np.testing.assert_array_equal(y.native, np.exp(b.logp) * b._scale[0])
    np.testing.assert_allclose([y.teacher, y.calibration, y.native], grouped(*args), atol=1.e-15)
    blank = build(batch([[], []], []), *args[1:])
    assert blank.teacher.size == 0 and blank.diagnostics["known_named"] == 0


def test_no_uncommitted_identity_or_score_access():
    b, words, sizes, p, q, pn, qn = fixture()
    original = build(b, words, sizes, p, q, pn, qn)
    short = batch([[19, 7, 91], [51, 80]], b.logp[:5])
    # Appending, removing or changing unseen dictionary IDs leaves earlier rows fixed.
    for suffix in ([], [91, 91, -1], [19, 51, 80]):
        d = np.array([91, 7] + suffix)
        out = build(short, d, sizes[:2], p[:2, :len(d)], q[:2, :len(d)], pn[:2], qn[:2])
        for field in ("teacher", "calibration", "native"):
            np.testing.assert_array_equal(getattr(out, field), getattr(original, field)[:5])
    q[2:, [0, 1]] = q[2:, [1, 0]]
    changed = build(b, words, sizes, p, q, pn, qn)
    np.testing.assert_array_equal(changed.teacher[:5], original.teacher[:5])
    assert np.any(changed.teacher[5:] != original.teacher[5:])


@pytest.mark.parametrize("i, loc, value", [
    (1, 0, 248070), (1, 1, 91), (2, 1, 4), (2, 0, 0), (2, 2, 1),
    (3, (0, 2), 1.e-300), (4, (0, 0), 0.), (4, (0, 1), np.nan),
    (5, 2, .11), (6, 0, 0.), (6, 1, np.inf)])
def test_invalid_laws(i, loc, value):
    args = fixture()
    args[i][loc] = value
    with pytest.raises(ValueError):
        build(*args)


def test_invalid_alignment_or_stale_batch():
    b, ids, sizes, p, q, pn, qn = fixture()
    p[0, [0, 1]] = p[0, [1, 0]]
    with pytest.raises(ValueError, match="native log probability"):
        build(b, ids, sizes, p, q, pn, qn)
    for attr, loc, value in (("words", 1, 19), ("ptr", 1, 0), ("_rest", 1, .9)):
        args = fixture()
        getattr(args[0], attr)[loc] = value
        with pytest.raises(ValueError):
            build(*args)
    with pytest.raises(ValueError, match="probability table"):
        build(b, ids, sizes, p.astype(np.float32), q, pn, qn)
    with pytest.raises(ValueError, match="listed unseen mass"):
        build(batch([[3]], [log(.8)]), np.array([2]), np.array([1]),
              np.array([[.7]]), np.array([[.5]]), np.array([.3]), np.array([.5]))
