"""Tied candidate refinements on the unchanged support and normalization of S."""

import numpy as np

import sketch_law as law

__all__ = ("predict", "objective")
_MODES = ("once", "fixed", "update")
_SIZE = 1168
_CAP = 12.0


def _unpack(x):
    """Four views of one C-packed FP64 vector, also used for gradient accumulation."""
    return (
        x[:640].reshape(40, 16),
        x[640:896].reshape(16, 16),
        x[896:1152].reshape(16, 16),
        x[1152:],
    )


def _windows(b):
    # Bound temporary [candidates,16] states. Never split or truncate a single list.
    i = 0
    while i < b.n:
        edge = int(b.ptr[i]) + 16384
        j = min(i + 4096, max(i + 1, int(np.searchsorted(b.ptr, edge, side="right")) - 1))
        yield slice(i, j), slice(int(b.ptr[i]), int(b.ptr[j]))
        i = j


class _Rows:
    """Ragged views of whole rows. Reductions follow the original packed order."""

    def __init__(self, b, rows, span):
        self.row = b._row[span] - rows.start
        self.logp = b.logp[span]
        self.rest = b._rest[rows]
        self.scale = b._scale[rows]
        ptr = b.ptr[rows.start : rows.stop + 1]
        self.present = ptr[1:] > ptr[:-1]
        self.starts = ptr[:-1][self.present] - span.start

    def sum(self, values):
        total = np.zeros((len(self.rest), *values.shape[1:]), np.float64)
        if len(self.starts):
            total[self.present] = np.add.reduceat(values, self.starts, axis=0)
        return total

    def probabilities(self, raw):
        law._check(np.isfinite(raw).all(), "nonfinite competition logits")
        delta = raw / _CAP
        np.tanh(delta, out=delta)
        delta *= _CAP
        q = self.logp + delta
        np.exp(q, out=q)
        z = self.rest + self.scale * self.sum(q)
        law._check(np.isfinite(z).all() and (z > 0).all(), "invalid normalizer")
        q *= (self.scale / z)[self.row]
        return delta, q, z


def _tanh(a):
    law._check(np.isfinite(a).all(), "nonfinite state")
    return np.tanh(a, out=a)


def _rounds(group, x, raw, weights, mode):
    A, W, V, v = weights
    h = _tanh(x @ A)
    u = h
    _, q0, _ = group.probabilities(raw)
    tape = []
    q = q0
    for _ in range(1 if mode == "once" else 2):
        # The residual group has zero hidden vector. Do not renormalize listed mass.
        p = q0 if mode == "fixed" else q
        m = group.sum(p[:, None] * h)
        prev = u
        u = _tanh(h + prev @ W + (m @ V)[group.row])
        delta, q, z = group.probabilities(raw + u @ v)
        tape.append((prev, p, m, u, delta))
    return q, z, tape


def _backward(group, x, tape, weights, mode, gradient, d_delta):
    """Reverse only the final NLL. p0 uses frozen theta and has no trainable inputs."""
    _, W, V, v = weights
    gA, gW, gV, gv = gradient
    h = tape[0][0]
    dh = np.zeros_like(h)
    du = np.zeros_like(h)
    for t in reversed(range(len(tape))):
        prev, p, m, u, delta = tape[t]
        if d_delta is not None:
            dlogit = d_delta * (1.0 - (delta / _CAP) ** 2)
            gv += u.T @ dlogit
            du += dlogit[:, None] * v
        da = du * (1.0 - u * u)
        dh += da
        gW += prev.T @ da
        du = da @ W.T
        shared = group.sum(da)
        gV += m.T @ shared
        dm = shared @ V.T
        broadcast = dm[group.row]
        dh += p[:, None] * broadcast

        d_delta = None
        if t and mode == "update":
            # dp_i = h_i dot dm. The softmax also includes an unlisted atom
            # with zero derivative. Its mass remains in the denominator.
            dp = np.einsum("ij,ij->i", h, broadcast)
            mean = np.einsum("ij,ij->i", m, dm)
            d_delta = p * (dp - mean[group.row])
    # u0 and the direct, repeated h input are the very same activation.
    gA += x.T @ ((dh + du) * (1.0 - h * h))


def _compute(b, theta, params, mode, indices=None):
    law._check(isinstance(b, law.Batch) and b.X.shape[1] == 40, "expected a 40-feature batch")
    law._check(type(mode) is str and mode in _MODES, "unknown competition mode")
    law._check(
        not np.ma.isMaskedArray(theta) and not np.ma.isMaskedArray(params), "masked parameter"
    )
    theta = law._array(theta, np.float64, (40,), "theta")
    params = law._array(params, np.float64, (_SIZE,), "params")
    law._check(
        params.flags.c_contiguous and np.isfinite(params).all() and np.isfinite(theta).all(),
        "invalid packed parameters",
    )
    weights = _unpack(params)
    training = indices is not None
    grad = np.zeros(_SIZE) if training else None
    listed = None if training else np.empty(len(b.words))
    z = np.empty(b.n)
    # Match the packed S matrix-vector call, including its block boundaries.
    # Recycle logits only after each window finishes using the frozen scores.
    raw = np.empty(len(b.words))
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            for s in law._blocks(b.X):
                raw[s] = b.X[s].astype(np.float64, order="C") @ theta
            for rows, span in _windows(b):
                group = _Rows(b, rows, span)
                x = b.X[span].astype(np.float64, order="C")
                q, normalizer, tape = _rounds(group, x, raw[span], weights, mode)
                raw[span] = tape[-1][-1]
                z[rows] = normalizer
                if training:
                    # The validated targets contain at most one listed index per row.
                    lo, hi = np.searchsorted(indices, (span.start, span.stop))
                    d_delta = q.copy()
                    d_delta[indices[lo:hi] - span.start] -= 1.0
                    _backward(group, x, tape, weights, mode, _unpack(grad), d_delta)
                else:
                    listed[span] = q
                del x, tape
            if training:
                grad /= b.n
                law._check(np.isfinite(grad).all(), "nonfinite competition gradient")
    except FloatingPointError as exc:
        raise ValueError("unsafe competition arithmetic") from exc
    return raw, listed, z, grad


def predict(b, theta, params, mode):
    """Predict from a target-free sketch_law.Batch and the frozen S coefficients.

    params is the C-flattened concatenation of A[40,16], W[16,16], V[16,16]
    and v[16]. 'once' reads p0 once, 'fixed' twice, 'update' reads p0 then p1.
    """
    delta, listed, z, _ = _compute(b, theta, params, mode)
    logz = np.log(z)
    residual = b._rest / z
    law._check(
        np.allclose(b._sum(listed) + residual, 1.0, rtol=0.0, atol=1e-12), "unnormalized row"
    )
    pred = law._greedy(b, delta)
    f = law.Forecast(listed, residual, logz, b._adjustment, b._scale, pred, delta, b)
    for a in (listed, residual, logz, f.adjustment, f.scale, pred, delta):
        if a is not None:
            a.setflags(write=False)
    return f


def objective(b, theta, params, mode, labels, target):
    """Mean final, unclipped NLL and its gradient with respect to params alone."""
    law._check(isinstance(b, law.Batch), "expected sketch_law.Batch")
    observed = b._targets(labels, target)
    lp, inside, j = observed
    delta, _, z, grad = _compute(b, theta, params, mode, j)
    logz = np.log(z)
    nll, clipped = law._loss(b, delta, logz, observed)
    if clipped.any():
        # Keep the frozen validation and recover pre-display values for the objective.
        nll = logz - lp
        nll[inside] -= delta[j] + np.log(b._scale[inside])
    value = float(nll.mean())
    law._check(np.isfinite(value), "nonfinite competition objective")
    return value, grad
