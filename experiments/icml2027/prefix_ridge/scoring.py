"""Fit a small smooth tilt on the fixed distribution of the one-update reader O."""

from dataclasses import dataclass

import numpy as np

import sketch_law as law
from . import _array, _need

ARMS = ("D", "K", "T", "E")
DIM, CAP, L2 = 56, 4., 1.e-4


def features(base, evidence):
    """No observed IDs. None selects D, the calibration control with the same parameter count."""
    _need(isinstance(base, law.Forecast) and base._batch.X.shape[1] == 40,
          "supply O on the unchanged S list")
    b = base._batch
    x = b.X
    if evidence is None:
        # Posting count, matched suffix length and best bit agreement, all already in S.
        raw = x[:, [14, 16, 23]].astype(np.float64)
    else:
        raw = _array(evidence, np.float64, 2)
    _need(raw.shape == (len(b.words), 3) and np.isfinite(raw).all(), "invalid evidence")
    h = np.arcsinh(raw)
    z = np.column_stack((np.ones(len(x)), h, h*h))
    common = np.column_stack((x[:, [0, 1, 7, 8, 10, 11, 5]], base.delta / 12.))
    values = (z[:, :, None] * common[:, None, :]).reshape(len(x), DIM)
    _need(np.isfinite(values).all() and (np.abs(values) < 1.e5).all(), "invalid features")
    return np.ascontiguousarray(values, dtype=np.float32)


def _weights(coef):
    coef = _array(coef, np.float64, 1)
    _need(coef.shape == (DIM,) and np.isfinite(coef).all(), "invalid parameters")
    return coef


def _matrix(x, n):
    x = _array(x, np.float32, 2)
    _need(x.shape == (n, DIM) and np.isfinite(x).all(), "invalid features")
    return x


def design_rank(x):
    """Compute the numerical rank in FP64 without squaring the condition number."""
    x = _matrix(x, len(x))
    r = np.empty((0, DIM), np.float64)
    for part in law._blocks(x):
        r = np.linalg.qr(np.vstack((r, x[part])), mode="r")
    if not len(r):
        return 0
    s = np.linalg.svd(r, compute_uv=False)
    _need(np.isfinite(s).all(), "invalid singular values")
    return int(np.count_nonzero(s > s[0] * 1.e-7))


def _apply(x, coef, listed, residual, ptr):
    # Exponentiate only the additional tilt. O has already normalized the vocabulary.
    u = np.empty(len(listed), np.float64)
    for part in law._blocks(x):
        u[part] = x[part].astype(np.float64, order="C") @ coef
    _need(np.isfinite(u).all(), "invalid log adjustment")
    np.tanh(u / CAP, out=u)
    u *= CAP
    mass = listed * np.exp(u)
    z = residual.copy()
    present = ptr[1:] != ptr[:-1]
    if present.any():
        z[present] += np.add.reduceat(mass, ptr[:-1][present])
    _need(np.isfinite(z).all() and (z > 0.).all(), "empty distribution")
    mass /= np.repeat(z, np.diff(ptr))
    return u, mass, z


def predict(base, x, coef):
    """Return a full-vocabulary forecast before accepting any target."""
    _need(isinstance(base, law.Forecast), "supply the base forecast")
    b = base._batch
    u, mass, z = _apply(_matrix(x, len(b.words)), _weights(coef),
                        base.listed, base.residual, b.ptr)
    rest = base.residual / z
    _need(np.allclose(b._sum(mass) + rest, 1., rtol=0., atol=1e-12), "invalid normalized mass")
    delta = base.delta + u
    pred = law._greedy(b, delta)
    logz = base.logz + np.log(z)
    for v in (mass, rest, logz, delta, pred):
        if v is not None:
            v.setflags(write=False)
    return law.Forecast(mass, rest, logz, b._adjustment, b._scale, pred, delta, b)


@dataclass(frozen=True)
class Examples:
    """One fitting problem in ragged row order. Outside-list observations have location −1."""

    x: np.ndarray
    listed: np.ndarray
    residual: np.ndarray
    ptr: np.ndarray
    target: np.ndarray
    loss: np.ndarray

    def __post_init__(self):
        p = _array(self.ptr, np.int32, 1)
        z = _array(self.residual, np.float64, 1)
        a = _array(self.listed, np.float64, 1)
        y = _array(self.target, np.int32, 1)
        loss = _array(self.loss, np.float64, 1)
        _matrix(self.x, len(a))
        _need(len(p) > 1 and len(p)-1 == len(z) == len(loss) == len(y)
              and p[0] == 0 and p[-1] == len(a) and np.all(p[1:] >= p[:-1]),
              "invalid row alignment")
        _need(np.all((y == -1) | ((p[:-1] <= y) & (y < p[1:])))
              and np.isfinite(loss).all() and (loss >= -law._TOL).all(), "misplaced observation")
        _need((z >= 0.).all() and (a >= 0.).all() and (z[y == -1] > 0.).all(), "invalid mass")
        total = z.copy()
        keep = p[1:] != p[:-1]
        if keep.any():
            total[keep] += np.add.reduceat(a, p[:-1][keep])
        _need(np.allclose(total, 1., rtol=0., atol=1e-12), "unnormalized inputs")

    @classmethod
    def observed(cls, base, x, labels, target):
        """Build training observations only after freezing the base and evidence."""
        b = base._batch
        lp, inside, j = b._targets(labels, target)
        loss = base.logz - lp
        loss[inside] -= base.delta[j] + np.log(b._scale[inside])
        ids = np.full(b.n, -1, np.int32)
        ids[inside] = j
        return cls(x, base.listed, base.residual, b.ptr, ids, loss)

    @classmethod
    def join(cls, rows):
        """Concatenate in supplied order without reranking or dropping an unlisted target."""
        rows = tuple(rows)
        _need(len(rows) and all(isinstance(v, cls) for v in rows), "expected fitting rows")
        offsets = np.cumsum([0] + [len(r.listed) for r in rows], dtype=np.int64)
        _need(offsets[-1] < 2**31, "too many entries")
        starts = np.concatenate([r.ptr[:-1] + off for r, off in zip(rows, offsets[:-1], strict=True)])
        ids = np.concatenate([np.where(r.target < 0, -1, r.target + off)
                              for r, off in zip(rows, offsets[:-1], strict=True)])
        return cls(np.concatenate([r.x for r in rows]), np.concatenate([r.listed for r in rows]),
                   np.concatenate([r.residual for r in rows]), np.r_[starts, offsets[-1]].astype(np.int32),
                   ids.astype(np.int32), np.concatenate([r.loss for r in rows]))

    def objective(self, coef):
        """Mean raw NLL plus half the fixed L2 penalty. Differentiate all listed competitors."""
        coef = _weights(coef)
        u, q, z = _apply(self.x, coef, self.listed, self.residual, self.ptr)
        j = self.target[self.target != -1]
        n = len(z)
        value = ((self.loss + np.log(z)).sum() - u[j].sum()) / n + (.5 * L2) * (coef @ coef)
        q[j] -= 1.
        q *= 1. - (u / CAP)**2
        grad = np.zeros_like(coef)
        for part in law._blocks(self.x):
            grad += self.x[part].astype(np.float64, order="C").T @ q[part]
        grad /= n
        grad += L2 * coef
        _need(np.isfinite(value) and np.isfinite(grad).all(), "nonfinite objective")
        return float(value), grad

    def fit(self):
        """No tuning, validation feedback, or checkpoint selection."""
        from scipy.optimize import minimize

        result = minimize(self.objective, np.zeros(DIM), method="L-BFGS-B", jac=True,
                          options=dict(maxiter=500, ftol=1.e-12, gtol=1.e-8))
        _need(result.success and np.isfinite(result.fun), "optimization failed")
        _weights(result.x)
        return result
