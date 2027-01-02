"""Synthetic lexical and ragged panels. No trained features or weights."""

import numpy as np
import pytest

import sketch_law as law
from lexical_residual.scoring import fit, linear, objective, predict


def panel(ranked):
    rng = np.random.default_rng(4117)
    # Ranked rows have the lexical shortlist shape, including the top 15
    # and a reserved sixteenth ID. Generic rows include empties.
    n, vocab, width = (256, 64, 40) if ranked else (31, 12, 7)
    p = rng.dirichlet(np.ones(vocab), n)
    logp = np.log(p)
    rank = np.argsort(-p, axis=1)
    rows, ids, ptr = np.arange(n), [], [0]
    for i in rows:
        if ranked:
            ids.extend(rank[i, :15])
            ids.extend(rng.permutation(rank[i, 16:])[:i % 33])
        else:
            ids.extend(rng.permutation(vocab)[:i % vocab])
        ptr.append(len(ids))
    ptr = np.asarray(ptr, np.int32)
    ids = np.asarray(ids, np.int32)
    X = rng.normal(size=(len(ids), width)).astype(np.float32)
    X[:, 0] = 1.
    info = {}
    labels = rng.integers(vocab, size=n, dtype=np.int32)
    if ranked:
        first, reserved = rank[:, 0].astype(np.int32), rank[:, 15].astype(np.int32)
        info = dict(top=first, high=logp[rows, first], residual_top=reserved,
                    residual_high=logp[rows, reserved])
        labels[::3] = first[::3]
        labels[1::3] = reserved[1::3]
    b = law.Batch(ptr, ids, logp[np.repeat(rows, np.diff(ptr)), ids], X, **info)
    return (b, rng.normal(size=width), rng.normal(size=(len(ids), 6)),
            labels, logp[rows, labels], p)


def same(f, g, y, target):
    assert type(g) is law.Forecast and f._batch is g._batch
    for name in ("listed", "residual", "logz", "adjustment", "scale", "pred", "delta"):
        old, new = getattr(f, name), getattr(g, name)
        if old is None:
            assert new is None
        else:
            assert old.dtype == new.dtype and old.shape == new.shape
            assert old.tobytes() == new.tobytes()
            assert not new.flags.writeable
    a, b = f.observe(y, target), g.observe(y, target)
    np.testing.assert_array_equal(a.nll, b.nll)
    np.testing.assert_array_equal(a.hit, b.hit)
    np.testing.assert_array_equal(a.clipped, b.clipped)


@pytest.mark.parametrize("ranked", [False, True])
def test_zero_exact(ranked):
    b, theta, z, y, target, _ = panel(ranked)
    frozen = law.predict(b, theta)
    offset = linear(b, theta)
    assert offset.dtype == np.float64 and not offset.flags.writeable
    z.flags.writeable = False
    same(frozen, predict(b, offset, z, np.zeros(6)), y, target)
    loss, _ = objective(b, offset, z, y, target, np.zeros(6))
    assert loss == frozen.observe(y, target).nll.mean()


def test_linear_crosses_original_block_boundary():
    rng = np.random.default_rng(11)
    m, d = 13115, 40
    X = rng.normal(size=(d, m)).astype(np.float32).T
    theta = rng.normal(size=d)
    b = law.Batch(np.array([0, m], np.int32), np.arange(m, dtype=np.int32),
                  np.full(m, -15.), X)
    offset = linear(b, theta)
    split = (1 << 19) // d
    expected = np.concatenate([np.array(a, dtype=np.float64, order="C") @ theta
                               for a in (X[:split], X[split:])])
    assert offset.tobytes() == expected.tobytes()
    same(law.predict(b, theta), predict(b, offset, np.ones((m, 6)), np.zeros(6)),
         np.array([42], np.int32), np.array([-15.]))


@pytest.mark.parametrize("ranked", [False, True])
def test_dense_oracle_and_gradient(ranked):
    b, theta, z, y, target, p = panel(ranked)
    offset = linear(b, theta)
    beta = np.array([1.7, -.3, .1, -.5, 1., .2])
    l2 = .23
    f = predict(b, offset, z, beta)
    rows = np.arange(b.n)
    listed = np.repeat(rows, np.diff(b.ptr)), b.words
    raw = np.zeros_like(p)
    raw[listed] = offset + z @ beta
    dense = p * np.exp(12 * np.tanh(raw / 12))
    dense /= dense.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(f.listed, dense[listed], atol=1.e-14)
    np.testing.assert_allclose(f.observe(y, target).nll, -np.log(dense[rows, y]), atol=2.e-14)
    if ranked:
        np.testing.assert_array_equal(f.pred, dense.argmax(axis=1))
    args = b, offset, z, y, target
    value, gradient = objective(*args, beta, l2=l2)
    assert value == pytest.approx(-np.log(dense[rows, y]).mean() + .5 * l2 * beta @ beta,
                                  abs=2.e-14)
    eps = 1.e-5
    fd = [(objective(*args, beta + d, l2=l2)[0] - objective(*args, beta - d, l2=l2)[0])
          / (2 * eps) for d in eps * np.eye(6)]
    np.testing.assert_allclose(gradient, fd, atol=1.e-9, rtol=0)


def test_clamped_row_and_empty_row():
    lp = np.log([.6, .4])
    lp[1] = np.float32(lp[1])
    b = law.Batch(np.array([0, 2, 2], np.int32), np.array([0, 1], np.int32), lp,
                  np.array([[-1.], [1.]], np.float32))
    offset = linear(b, np.array([40.]))
    z, beta = np.eye(2, 6), np.ones(6)
    y, target = np.array([1, 2], np.int32), np.log([.4, .2])
    f = predict(b, offset, z, beta)
    np.testing.assert_array_equal(f.observe(y, target).clipped, [True, False])
    loss, grad = objective(b, offset, z, y, target, beta)
    assert loss == pytest.approx(-np.log(.2) / 2 + 3.e-4)
    np.testing.assert_array_equal(grad, 1.e-4 * beta)
    assert f.residual[1] == 1.


def test_fit_returns_checked_six_parameter_result():
    b, theta, z, y, target, _ = panel(False)
    args = b, linear(b, theta), z, y, target
    initial = objective(*args, np.zeros(6))[0]
    result = fit(*args)
    assert result.success and result.x.shape == (6,) and result.fun < initial
    value, grad = objective(*args, result.x)
    assert value == result.fun
    np.testing.assert_array_equal(grad, result.jac)
    assert np.max(np.abs(grad)) < 1.e-6
    assert not fit(*args, maxiter=1).success


def test_bad_inputs():
    b, theta, z, y, target, _ = panel(False)
    offset, beta = linear(b, theta), np.ones(6)
    for bad in (theta[:-1], theta.astype(np.float32), theta * np.inf):
        with pytest.raises(ValueError):
            linear(b, bad)
    for i, x in enumerate((offset, z, beta), start=1):
        for bad in (x[:-1], x.astype(np.float32), np.full(x.shape, np.nan)):
            args = [b, offset, z, beta]
            args[i] = bad
            with pytest.raises(ValueError):
                predict(*args)
    for invalid in (-1., np.inf, True):
        with pytest.raises(ValueError):
            objective(b, offset, z, y, target, beta, l2=invalid)
    with pytest.raises(ValueError):
        fit(b, offset, z, y, target, maxiter=0)
    with pytest.raises(ValueError):
        objective(b, offset, z, y[:-1], target, beta)
    with pytest.raises(ValueError):
        predict(b, offset, np.full(z.shape, 1.e308), beta)


def test_all_empty_only_regularization():
    b = law.Batch(np.zeros(3, np.int32), np.empty(0, np.int32), np.empty(0),
                  np.empty((0, 4), np.float32))
    offset, z = linear(b, np.ones(4)), np.empty((0, 6))
    beta = np.arange(6, dtype=np.float64)
    y, target = np.array([1, 2], np.int32), np.array([-1., -1000.])
    f = predict(b, offset, z, beta)
    np.testing.assert_array_equal(f.observe(y, target).nll, -target)
    loss, grad = objective(b, offset, z, y, target, beta, l2=.5)
    assert loss == 500.5 + .25 * beta @ beta
    np.testing.assert_array_equal(grad, .5 * beta)


def test_repaired_mass_stays_exact_with_native_rounding():
    exact = np.log([.55, .45])
    lp = exact.copy()
    lp[1] = np.float32(lp[1])
    b = law.Batch(np.array([0, 2], np.int32), np.array([3, 8], np.int32), lp,
                  np.eye(2, dtype=np.float32), top=np.array([3], np.int32), high=exact[:1],
                  residual_top=np.array([-1], np.int32), residual_high=np.array([-np.inf]))
    theta = np.array([-2., 1.])
    offset, z = linear(b, theta), np.eye(2, 6)
    base = law.predict(b, theta)
    assert base.adjustment[0] > 0 and base.residual[0] == 0
    same(base, predict(b, offset, z, np.zeros(6)), np.array([8], np.int32), exact[1:])
    beta = np.arange(6, dtype=np.float64)
    same(law.predict(b, theta + beta[:2]), predict(b, offset, z, beta),
         np.array([8], np.int32), exact[1:])
