"""Synthetic checks against probabilities and independent optimization arithmetic."""

import numpy as np
import pytest

from copy_state import RIDGE, Record, objective, sigmoid, state
from copy_state.controls import analyze, controls, fit_all, predict


def synthetic(n, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.001, 0.3, (n, 8, 32))
    u = rng.normal(0.0, 2.0, size=v.shape)
    g = sigmoid(u)
    # Groups of consecutive pointer successes with duplicate positions.
    events = rng.random((n, 8, 1)) < 0.55
    p = np.where(events, rng.uniform(0.5, 0.9, v.shape), 0.0)
    p = np.where(rng.random(v.shape) < 0.05, 0.4, p)
    a = g * p + (1 - g) * v
    with np.errstate(divide="ignore"):
        z = u + np.log(p) - np.log(v)
    return Record(u, z, -np.log(a)), v, p


def test_exact_likelihood_and_bound():
    r, v, p = synthetic(8)
    for shift in (-12.0, -0.03, 0.0, 0.56, 22.0):
        d = np.full_like(v, shift)
        g = sigmoid(r.u + d)
        expected = -np.log(g * p + sigmoid(-r.u - d) * v)
        np.testing.assert_allclose(r.changed(d), expected, atol=1e-12, rtol=1e-12)
    q = sigmoid(r.z)
    assert (q[p == 0.0] == 0.0).all()
    np.testing.assert_allclose(q, sigmoid(r.u) * p / np.exp(-r.cost), atol=1e-12)


def test_state_is_strictly_delayed_and_bounded():
    q = np.ones((2, 32))
    g = np.zeros_like(q)
    x = state(g, q)
    np.testing.assert_allclose(x[0], 1 - (7.0 / 8) ** np.arange(32))
    q[0, 9:] = 0.0
    y = state(g, q)
    np.testing.assert_array_equal(x[0, :10], y[0, :10])
    np.testing.assert_array_equal(x[1], y[1])
    assert y[0, 10] < x[0, 10]
    with pytest.raises(ValueError):
        state(g[:, :31], q[:, :31])


def test_gradient_and_hessian_against_finite_differences():
    r, _, _ = synthetic(3)
    x = r.features().reshape(-1, 4)
    w = np.array([0.1, -0.2, 0.7, -1.0])
    cost = lambda w: objective(w, x, r.u.ravel(), sigmoid(r.z.ravel()))
    _, grad, h = cost(w)
    for j in range(4):
        delta = np.eye(4)[j] * 1e-5
        f, p, _ = cost(w + delta)
        b, m, _ = cost(w - delta)
        np.testing.assert_allclose((f - b) / 2e-5, grad[j], atol=1e-9)
        np.testing.assert_allclose((p - m) / 2e-5, h[:, j], atol=1e-9)
    assert np.linalg.eigvalsh(h).min() >= RIDGE - 1e-12


def test_training_bound_and_first_prediction():
    train, *_ = synthetic(5)
    r, *_ = synthetic(4, seed=43)
    fits = fit_all(train)
    for tag, info in fits.items():
        assert info["gradient"] < 1e-8 and info["bound"] <= 1e-10
        assert info["training_gain"] >= -1e-10
        assert len(info["weights"]) == {"B": 1, "C": 3}.get(tag, 4)
    scores = predict(r, fits)
    np.testing.assert_array_equal(scores["D"][..., 0], scores["D_zero"][..., 0])
    new_z = r.z.copy()
    new_z[..., 12:] = 10.0
    alt = Record(r.u, new_z, r.cost)
    old, new = r.features(), alt.features()
    np.testing.assert_array_equal(old[..., :13, :], new[..., :13, :])
    assert (old[..., 13:, :] != new[..., 13:, :]).any()
    for x in controls(r).values():
        assert x.shape == (*r.u.shape, 4)
        assert (x[..., 0, 3] == 0).all()


def test_matched_bootstrap_and_bad_records():
    train, *_ = synthetic(256)
    r, *_ = synthetic(128, seed=43)
    out = analyze(train, r, r)
    assert out["eligible_development"] is True
    stats = out["effects"]
    assert stats["16K"]["first"]["D_zero_minus_D"]["ci95"] == [0, 0]
    assert stats["16K_minus_4K"]["all"]["C_minus_D"]["ci95"] == [0, 0]
    with pytest.raises(ValueError):
        analyze(r, r, r)
    with pytest.raises(ValueError):
        Record(r.u, r.z * 1.0, -r.cost)
    with pytest.raises(ValueError):
        Record(r.u, np.full_like(r.u, np.inf), r.cost)
