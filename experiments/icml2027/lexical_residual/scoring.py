"""Six FP64 residual coefficients inside a frozen sketch_law logit bound."""

import numpy as np

import sketch_law as law

__all__ = ["linear", "predict", "objective", "fit"]
_WIDTH = 6


def _vector(a, n, name):
    a = law._array(a, np.float64, (n,), name)
    law._check(np.isfinite(a).all(), f"nonfinite {name}")
    return a


def linear(batch, theta):
    """Freeze raw scores per original batch, before combining rows for fitting.

    Keep the exact GEMV block boundaries and C-order conversions of
    sketch_law._forward. A regrouped matrix can round differently at a tail.
    """
    law._check(isinstance(batch, law.Batch), "expected sketch_law.Batch")
    theta = _vector(theta, batch.X.shape[1], "theta")
    raw = np.empty(len(batch.words))
    with np.errstate(over="ignore", invalid="ignore"):
        for s in law._blocks(batch.X):
            raw[s] = batch.X[s].astype(np.float64, order="C") @ theta
    law._check(np.isfinite(raw).all(), "nonfinite frozen predictor")
    raw.setflags(write=False)
    return raw


def _inputs(batch, offset, z):
    law._check(isinstance(batch, law.Batch), "expected sketch_law.Batch")
    m = len(batch.words)
    offset = _vector(offset, m, "offset")
    z = law._array(z, np.float64, (m, _WIDTH), "residual features")
    for s in law._blocks(z):
        law._check(np.isfinite(z[s]).all(), "nonfinite residual features")
    return offset, z


def _forward(b, offset, z, beta):
    # Preserve the frozen law bit-for-bit at zero, including signed zeros.
    if beta.any():
        with np.errstate(over="ignore", invalid="ignore"):
            delta = z @ beta
            delta += offset
        law._check(np.isfinite(delta).all(), "nonfinite linear predictor")
    else:
        delta = offset.copy()
    delta /= law._BOUND
    np.tanh(delta, out=delta)
    delta *= law._BOUND
    q = b.logp + delta
    np.exp(q, out=q)
    normalizer = b._rest + b._scale * b._sum(q)
    law._check(np.isfinite(normalizer).all() and (normalizer > 0).all(), "invalid normalizer")
    q *= (b._scale / normalizer)[b._row]
    return delta, q, normalizer


def predict(batch, offset, z, beta):
    """Forecast without labels, using 12 tanh((offset + z @ beta) / 12)."""
    offset, z = _inputs(batch, offset, z)
    delta, q, normalizer = _forward(batch, offset, z, _vector(beta, _WIDTH, "beta"))
    residual = batch._rest / normalizer
    law._check(np.allclose(batch._sum(q) + residual, 1., rtol=0., atol=1.e-12),
               "unnormalized row")
    pred = law._greedy(batch, delta)
    f = law.Forecast(q, residual, np.log(normalizer), batch._adjustment, batch._scale,
                     pred, delta, batch)
    for a in (q, residual, f.logz, f.adjustment, f.scale, pred, delta):
        if a is not None:
            a.setflags(write=False)
    return f


def _objective(beta, batch, offset, z, observed, l2):
    beta = _vector(beta, _WIDTH, "beta")
    delta, q, normalizer = _forward(batch, offset, z, beta)
    nll, clipped = law._loss(batch, delta, np.log(normalizer), observed)
    # Reuse the two entry vectors for the loss derivative and tanh Jacobian.
    q[observed[2]] -= 1.
    if clipped.any():
        q[clipped[batch._row]] = 0.
    delta /= law._BOUND
    np.square(delta, out=delta)
    np.subtract(1., delta, out=delta)
    q *= delta
    with np.errstate(over="ignore", invalid="ignore"):
        value = nll.mean() + (.5 * l2) * (beta @ beta)
        gradient = (z.T @ q) / batch.n + l2 * beta
    law._check(np.isfinite(value) and np.isfinite(gradient).all(), "nonfinite objective or gradient")
    return float(value), gradient


def _training(batch, offset, z, labels, target, l2):
    law._check(law._nonnegative(l2), "invalid regularization")
    offset, z = _inputs(batch, offset, z)
    return batch, offset, z, batch._targets(labels, target), l2


def objective(batch, offset, z, labels, target, beta, *, l2=1.e-4):
    """Return mean NLL plus half the residual L2 penalty and its six derivatives."""
    return _objective(beta, *_training(batch, offset, z, labels, target, l2))


def fit(batch, offset, z, labels, target, *, l2=1.e-4, maxiter=500):
    """One zero-start L-BFGS-B fit. Inspect the returned OptimizeResult for convergence."""
    law._check(type(maxiter) is int and maxiter > 0, "invalid iteration limit")
    args = _training(batch, offset, z, labels, target, l2)
    from scipy.optimize import minimize

    return minimize(_objective, np.zeros(_WIDTH), args=args, method="L-BFGS-B", jac=True,
                    options=dict(maxiter=maxiter, ftol=1.e-12, gtol=1.e-8))
