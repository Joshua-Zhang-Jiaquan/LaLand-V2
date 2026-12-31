import numpy as np
import pytest

from copy_state import Record, sigmoid
from copy_state.controls import fit_all
from cue_feedback import fit, apply, analyze, prepare, METHODS


def simulated():
    rng = np.random.default_rng(42)
    shape = (5, 8, 32)
    logits = rng.normal(0, 1, shape)
    g = sigmoid(logits)
    v, p = rng.uniform(0.01, 0.5, size=(2, *shape))
    p[rng.uniform(size=shape) < 0.6] = 0
    posterior = np.full(shape, -np.inf)
    valid = p > 0
    posterior[valid] = logits[valid] + np.log(p[valid] / v[valid])
    r = Record(logits, posterior, -np.log(g * p + (1 - g) * v))
    flags = np.zeros((5, 8, 2), np.bool_)
    flags[:, ::2, 0] = True
    flags[:, ::4, 1] = True
    return r, v, p, flags


def test_explicit_probabilities_and_causal_order():
    r, v, p, flags = simulated()
    baseline = fit_all(r)
    second = fit(r, flags, baseline)
    values, err = apply(r, flags, baseline, second)
    assert err < 1e-12
    first = np.asarray(baseline["D"]["weights"])
    added = np.asarray(second["W"]["weights"])
    for i in range(5):
        for j in range(8):
            state = 0.0
            w = first + (added if flags[i, j, 1] else 0.0)
            for t in range(32):
                key = (i, j, t)
                g = 1 / (1 + np.exp(-r.u[key]))
                d = w[0] + w[1] * (2 * g - 1) + w[2] * float(t == 0) + w[3] * state
                corrected = 1 / (1 + np.exp(-r.u[key] - d))
                loss = -np.log(corrected * p[key] + (1 - corrected) * v[key])
                assert abs(loss - values["W"][key]) < 1e-12
                q = g * p[key] / (g * p[key] + (1 - g) * v[key])
                state = (7 * state + q - g) / 8
    # Replacing the current posterior must not affect the current correction.
    z = r.z.copy()
    z[:, :, 8:] = r.u[:, :, 8:]
    cost = r.cost.copy()
    cost[:, :, 8:] = -np.log(v[:, :, 8:])
    other = Record(r.u, z, cost)
    x = prepare(r, flags, baseline)[-1]
    y = prepare(other, flags, baseline)[-1]
    for k in x:
        np.testing.assert_array_equal(x[k][..., :9, :], y[k][..., :9, :])


def test_local_exact_and_malformed_flags():
    r, _, _, flags = simulated()
    weights = fit_all(r)
    second = fit(r, flags, weights)
    values, _ = apply(r, np.zeros_like(flags), weights, second)
    for key in ("W", "F", "T"):
        np.testing.assert_array_equal(values[key], values["D"])
    flags[0, 1, 1] = True
    with pytest.raises(ValueError, match="flags"):
        apply(r, flags, weights, second)


def test_recovery_and_group_weighting():
    samples = {k: np.ones((236, 8, 32)) for k in METHODS}
    long = {k: t.copy() for k, t in samples.items()}
    long["W"][:59] = 0.5
    domains = ("english", "chinese", "math", "qa")
    out = analyze(long, samples, domains)
    assert out["all"]["D_minus_W"]["mean"] == 0.125
    np.testing.assert_allclose(out["all"]["D_minus_W"]["ci95"], [0.125, 0.125])
    samples["W"][1] += 1
    with pytest.raises(ValueError, match="local"):
        analyze(long, samples, domains)
