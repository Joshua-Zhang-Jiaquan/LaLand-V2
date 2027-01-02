"""Fit one bounded sparse-list readout with hard and projected soft targets."""

import numpy as np

import sketch_law as law
from sketch_law import _check

__all__ = ("objective", "fit")

_MASS_TOL = 1.e-12


def _validate(batch, soft, l2, alpha):
    _check(isinstance(batch, law.Batch), "expected a sketch_law.Batch")
    _check(law._nonnegative(l2), "invalid regularization")
    _check(law._nonnegative(alpha) and alpha <= 1., "invalid soft weight")
    if soft is None:
        _check(alpha == 0., "missing soft probabilities")
        return None

    _check(not np.ma.isMaskedArray(soft), "masked soft targets")
    tau = law._array(soft, np.float64, batch.words.shape, "soft probabilities")
    # A tilt cannot create support at a listed atom of zero native mass.
    # Keep validation scratch bounded even when fitting all documents together.
    with np.errstate(under="ignore"):
        for s in law._blocks(batch.X):
            t = tau[s]
            _check(np.isfinite(t).all() and (t >= 0.).all(), "invalid soft probability")
            _check(((t == 0.) | (np.exp(batch.logp[s]) > 0.)).all(),
                   "unsupported listed soft target")
    with np.errstate(over="ignore"):
        total = batch._sum(tau)
    # Residual target mass is implicit. Permit only the original probability
    # normalization tolerance and never rescale supplied probabilities.
    _check((total <= 1. + _MASS_TOL).all(), "excess soft mass")
    _check(((batch._rest > 0.) | (total >= 1. - _MASS_TOL)).all(),
           "unsupported residual soft target")
    return tau


def _mixed(theta, batch, observed, tau, l2, alpha):
    delta, q, z = law._forward(batch, theta)
    logz = np.log(z)
    # The unlisted correction is zero. Collapse the sum of listed dot
    # products before dividing by the number of rows, including empty rows.
    value = alpha * (logz.mean() - (tau @ delta) / batch.n)
    if observed is not None:
        nll, clipped = law._loss(batch, delta, logz, observed)
        value += (1. - alpha) * nll.mean()
        # For unclipped hard rows the two copies of q sum to weight one.
        # A clipped row keeps only alpha times its soft gradient.
        _, inside, matched = observed
        if clipped.any():
            q[clipped[batch._row]] *= alpha
            matched = matched[~clipped[inside]]
        q[matched] -= 1. - alpha

    value += (.5 * l2) * (theta @ theta)
    delta /= law._BOUND
    np.square(delta, out=delta)
    np.subtract(1., delta, out=delta)
    grad = np.zeros_like(theta)
    for s in law._blocks(batch.X):
        q[s] -= alpha * tau[s]
        q[s] *= delta[s]
        grad += batch.X[s].astype(np.float64, order="C").T @ q[s]
    grad /= batch.n
    grad += l2 * theta
    _check(np.isfinite(value) and np.isfinite(grad).all(), "nonfinite objective or gradient")
    return float(value), grad


def objective(theta, batch, labels, target, soft, l2, alpha):
    """Mean mixed loss and FP64 gradient including a single L2 penalty.

    The soft loss omits the fixed native cross entropy, so its value can
    be negative. Supply listed probabilities in the original ragged order.
    At alpha=1 neither hard target array is accessed.
    """
    tau = _validate(batch, soft, l2, alpha)
    if alpha == 0.:
        return law.objective(theta, batch, labels, target, l2)
    observed = None if alpha == 1. else batch._targets(labels, target)
    return _mixed(theta, batch, observed, tau, float(l2), float(alpha))


def fit(batch, labels, target, soft, l2, alpha, *, maxiter=500, ftol=1.e-12, gtol=1.e-8):
    """Zero-start L-BFGS-B. Check the returned OptimizeResult before using its fit."""
    tau = _validate(batch, soft, l2, alpha)
    _check(type(maxiter) is int and 0 < maxiter <= 500
           and law._nonnegative(ftol) and law._nonnegative(gtol), "invalid optimization settings")
    if alpha == 0.:
        return law.fit(batch, labels, target, l2, maxiter=maxiter, ftol=ftol, gtol=gtol)

    from scipy.optimize import minimize

    # Validate and locate the fixed targets once, outside the search.
    observed = None if alpha == 1. else batch._targets(labels, target)
    args = (batch, observed, tau, float(l2), float(alpha))
    return minimize(_mixed, np.zeros(batch.X.shape[1]), args=args, method="L-BFGS-B", jac=True,
                    options=dict(maxiter=maxiter, ftol=ftol, gtol=gtol))
