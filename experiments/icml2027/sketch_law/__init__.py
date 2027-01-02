"""Smooth bounded correction of a normalized, frozen native token distribution."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

__all__ = ["Batch", "Forecast", "Score", "predict", "objective", "fit"]
_BOUND = 12.
_TOL = 2. ** -19


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _array(a, dtype, shape, name):
    _check(isinstance(a, np.ndarray) and a.dtype == dtype and a.shape == shape,
           f"invalid {name} shape or dtype")
    return np.asarray(a)


def _ids(a, n):
    x = _array(a, np.int32, (n,), "IDs")
    _check(np.all(x >= 0), "negative token ID")
    return x


def _logp(a, n):
    x = _array(a, np.float64, (n,), "log probabilities")
    _check(np.isfinite(x).all() and np.all(x <= 0), "invalid log probability")
    return x


def _blocks(X):
    # The FP64 scratch matrix for a block of 40 features is at most 4 MiB.
    step = max(1, (1 << 19) // X.shape[1])
    for start in range(0, len(X), step):
        yield slice(start, start + step)


class Batch:
    """Ragged, target-free inputs. Keep the supplied arrays unchanged for the batch lifetime."""

    def __init__(self, ptr, words, logp, X, *, top=None, high=None, residual_top=None,
                 residual_high=None):
        _check(isinstance(ptr, np.ndarray) and ptr.ndim == 1 and len(ptr) >= 2,
               "expected at least one position")
        self.n = len(ptr) - 1
        self.ptr = _array(ptr, np.int32, (self.n + 1,), "pointers")
        _check(ptr[0] == 0 and np.all(ptr[1:] >= ptr[:-1]), "invalid pointers")
        m = int(ptr[-1])
        self.words = _ids(words, m)
        self.logp = _logp(logp, m)
        _check(isinstance(X, np.ndarray) and X.ndim == 2 and X.shape[1] > 0, "missing features")
        self.X = _array(X, np.float32, (m, X.shape[1]), "features")
        for s in _blocks(self.X):
            _check(np.isfinite(self.X[s]).all(), "nonfinite feature")

        self._row = np.repeat(np.arange(self.n, dtype=np.int32), np.diff(ptr))
        packed = self._row.astype(np.int64)
        packed <<= 32
        packed |= self.words
        packed.sort()
        _check(np.all(packed[1:] != packed[:-1]), "duplicate listed ID")
        del packed
        mass = self._sum(np.exp(self.logp))
        _check(np.all(mass <= 1 + _TOL), "excess native listed mass")
        self._adjustment = np.maximum(mass - 1., 0.)
        self._scale = 1. / np.maximum(mass, 1.)
        self._rest = np.maximum(1. - mass, 0.)
        self._top = None
        if any(x is not None for x in (top, high, residual_top, residual_high)):
            self._ranking(top, high, residual_top, residual_high)

    def _sum(self, values):
        starts = self.ptr[:-1]
        present = starts != self.ptr[1:]
        out = np.zeros(self.n)
        out[present] = np.add.reduceat(values, starts[present])
        return out

    def _find(self, ids):
        row = self._row
        which = np.flatnonzero(self.words == ids[row])
        loc = np.full(self.n, -1, dtype=np.int32)
        loc[row[which]] = which
        return loc

    def _ranking(self, top, high, residual_top, residual_high):
        n = self.n
        self._top = _ids(top, n)
        self._high = _logp(high, n)
        self._other = _array(residual_top, np.int32, (n,), "residual top")
        self._other_lp = _array(residual_high, np.float64, (n,), "residual maximum")
        j = self._find(top)
        _check((j >= 0).all() and np.array_equal(self.logp[j], high), "missing exact native top")
        ceiling = np.maximum(high, high.astype(np.float32))
        _check((self.logp <= ceiling[self._row]).all(), "listed score exceeds native top")
        none = (residual_top == -1) & np.isneginf(residual_high) & (self._rest == 0)
        valid = (residual_top >= 0) & np.isfinite(residual_high) & (residual_high <= high)
        _check((none | valid).all() and (self._find(residual_top) < 0).all(),
               "invalid unlisted winner")
        _check((np.exp(residual_high) <= self._rest + _TOL).all(), "invalid residual mass")

    def _targets(self, labels, target):
        y = _ids(labels, self.n)
        lp = _logp(target, self.n)
        j = self._find(y)
        inside = j >= 0
        supplied = self.logp[j[inside]]
        actual = lp[inside]
        _check(((supplied == actual) | (supplied == actual.astype(np.float32))).all(),
               "target disagrees with listed score")
        outside = ~inside
        rest = self._rest[outside]
        used = np.exp(lp[outside])
        if self._top is not None:
            _check((lp <= self._high).all() and ((y != self._top) | (lp == self._high)).all(),
                   "target disagrees with native maximum")
            best = self._other_lp[outside]
            same = y[outside] == self._other[outside]
            _check((lp[outside] <= best).all() and (~same | (lp[outside] == best)).all(),
                   "target disagrees with residual maximum")
            used += np.where(same, 0., np.exp(best))
        _check(((rest > 0) & (used <= rest + _TOL)).all(), "unsupported residual target")
        return lp, inside, j[inside]


def _forward(b, theta):
    theta = _array(theta, np.float64, (b.X.shape[1],), "theta")
    _check(np.isfinite(theta).all(), "nonfinite coefficient")
    delta = np.empty(len(b.words))
    with np.errstate(over="ignore", invalid="ignore"):
        for s in _blocks(b.X):
            delta[s] = b.X[s].astype(np.float64, order="C") @ theta
    _check(np.isfinite(delta).all(), "nonfinite linear predictor")
    delta /= _BOUND
    np.tanh(delta, out=delta)
    delta *= _BOUND
    q = b.logp + delta
    np.exp(q, out=q)
    z = b._rest + b._scale * b._sum(q)
    _check(np.isfinite(z).all() and (z > 0).all(), "invalid normalizer")
    q *= (b._scale / z)[b._row]
    return delta, q, z


def _greedy(b, delta):
    if b._top is None:
        return None
    other = np.where(b._rest > 0, b._other_lp, -np.inf)
    value = b.logp + delta
    value += np.log(b._scale)[b._row]
    best = other.copy()
    np.maximum.at(best, b._row, value)
    winners = np.where(other == best, b._other, np.iinfo(np.int32).max)
    mask = value == best[b._row]
    np.minimum.at(winners, b._row[mask], b.words[mask])
    return winners


def _loss(b, delta, logz, observed):
    lp, inside, j = observed
    nll = logz - lp
    nll[inside] -= delta[j] + np.log(b._scale[inside])
    _check(np.isfinite(nll).all() and (nll >= -_TOL).all(), "invalid adjusted target loss")
    clipped = nll < 0
    nll[clipped] = 0.
    return nll, clipped


@dataclass(frozen=True, slots=True)
class Score:
    nll: np.ndarray
    hit: np.ndarray | None
    pred: np.ndarray | None
    clipped: np.ndarray


@dataclass(frozen=True, slots=True)
class Forecast:
    """Listed and residual group probabilities, computed without observed IDs."""

    listed: np.ndarray
    residual: np.ndarray
    logz: np.ndarray
    adjustment: np.ndarray
    scale: np.ndarray
    pred: np.ndarray | None
    delta: np.ndarray
    _batch: Batch

    def observe(self, labels, target):
        observed = self._batch._targets(labels, target)
        nll, clipped = _loss(self._batch, self.delta, self.logz, observed)
        hit = None if self.pred is None else self.pred == labels
        return Score(nll, hit, self.pred, clipped)


def predict(b, theta):
    """Form all probabilities and optional exact greedy choices from a target-free batch."""
    delta, q, z = _forward(b, theta)
    residual = b._rest / z
    _check(np.allclose(b._sum(q) + residual, 1., rtol=0., atol=1e-12), "unnormalized row")
    pred = _greedy(b, delta)
    f = Forecast(q, residual, np.log(z), b._adjustment, b._scale, pred, delta, b)
    for a in (q, residual, f.logz, f.adjustment, f.scale, pred, delta):
        if a is not None:
            a.setflags(write=False)
    return f


def _nonnegative(value):
    return isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value) and value >= 0


def _objective(theta, b, observed, l2):
    delta, q, z = _forward(b, theta)
    nll, clipped = _loss(b, delta, np.log(z), observed)
    value = nll.mean() + (.5 * l2) * (theta @ theta)
    # d loss / d delta = adjusted listed mass minus the accepted-ID indicator.
    q[observed[2]] -= 1.
    if clipped.any():
        q[clipped[b._row]] = 0.
    delta /= _BOUND
    np.square(delta, out=delta)
    np.subtract(1., delta, out=delta)
    q *= delta
    grad = np.zeros_like(theta)
    for s in _blocks(b.X):
        grad += b.X[s].astype(np.float64, order="C").T @ q[s]
    grad /= b.n
    grad += l2 * theta
    _check(np.isfinite(value) and np.isfinite(grad).all(), "nonfinite objective or gradient")
    return float(value), grad


def objective(theta, b, labels, target, l2):
    """Per-position mean NLL plus half the squared L2 penalty, with analytic gradient."""
    _check(_nonnegative(l2), "invalid regularization")
    return _objective(theta, b, b._targets(labels, target), l2)


def fit(b, labels, target, l2, *, maxiter=200, ftol=1e-12, gtol=1e-8):
    """One zero-start L-BFGS-B fit. Inspect the returned OptimizeResult before using .x."""
    from scipy.optimize import minimize

    _check(_nonnegative(l2) and type(maxiter) is int and maxiter > 0
           and _nonnegative(ftol) and _nonnegative(gtol), "invalid optimization settings")
    observed = b._targets(labels, target)
    return minimize(_objective, np.zeros(b.X.shape[1]), args=(b, observed, l2),
                    method="L-BFGS-B", jac=True, options=dict(maxiter=maxiter, ftol=ftol, gtol=gtol))
