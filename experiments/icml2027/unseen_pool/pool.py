"""Cross listed mass and within-list proportions at one frozen second update."""

import numpy as np

import competition as c
from competition import predict as _predict
import sketch_law as law

__all__ = ("forecasts",)
_NUMERIC = ("listed", "residual", "logz", "adjustment", "scale", "delta")


def _mass(values):
    # No floor or clipping. A zero or subnormal denominator cannot support
    # a reliable conditional distribution over this list.
    law._check(np.isfinite(values).all() and (values >= np.finfo(np.float64).tiny).all(),
               "empty or vanishing listed mass")
    return values


def _check_forecast(b, f):
    law._check(isinstance(f, law.Forecast) and f._batch is b, "wrong forecast support")
    for name in _NUMERIC:
        n = len(b.words) if name in ("listed", "delta") else b.n
        x = law._array(getattr(f, name), np.float64, (n,), name)
        law._check(np.isfinite(x).all(), "nonfinite forecast")
    law._check((f.listed >= 0).all() and (f.residual >= 0).all(), "negative probability")
    total = _mass(b._sum(f.listed)) + f.residual
    law._check(np.allclose(total, 1., rtol=0., atol=1e-12), "unnormalized row")
    if b._top is None:
        law._check(f.pred is None, "unexpected ranking")
    else:
        law._ids(f.pred, b.n)


def _match(original, replay):
    law._check(np.array_equal(original.pred, replay.pred), "changed endpoint winner")
    for name in _NUMERIC:
        left, right = getattr(original, name), getattr(replay, name)
        law._check(np.allclose(left, right, rtol=0., atol=2e-12),
                   f"changed endpoint {name}")


def _finish(b, delta, listed, z):
    f = law.Forecast(listed, b._rest / z, np.log(z), b._adjustment, b._scale,
                     law._greedy(b, delta), delta, b)
    for name in (*_NUMERIC, "pred"):
        value = getattr(f, name)
        if value is not None:
            value.setflags(write=False)
    return f


def _cross(b, theta, update):
    # Match both original matrix block boundaries and the per-list reduction
    # order. Unlisted words have zero hidden vectors and remain in every Z.
    A, W, V, v = c._unpack(np.asarray(update))
    raw = np.empty(len(b.words))
    for span in law._blocks(b.X):
        raw[span] = b.X[span].astype(np.float64, order="C") @ np.asarray(theta)
    outputs = {k: (np.empty_like(raw), np.empty_like(raw), np.empty(b.n)) for k in "BMDU"}
    for rows, span in c._windows(b):
        group = c._Rows(b, rows, span)
        h = c._tanh(b.X[span].astype(np.float64, order="C") @ A)
        _, p0, _ = group.probabilities(raw[span])
        m0 = group.sum(p0[:, None] * h)
        u1 = c._tanh(h + h @ W + (m0 @ V)[group.row])
        _, p1, _ = group.probabilities(raw[span] + u1 @ v)
        m1 = group.sum(p1[:, None] * h)
        s0, s1 = _mass(group.sum(p0)), _mass(group.sum(p1))
        pooled = {"B": m0, "M": (s1 / s0)[:, None] * m0,
                  "D": (s0 / s1)[:, None] * m1, "U": m1}
        base = h + u1 @ W
        for key, pool in pooled.items():
            u2 = c._tanh(base + (pool @ V)[group.row])
            delta, listed, z = outputs[key]
            delta[span], listed[span], z[rows] = group.probabilities(raw[span] + u2 @ v)
    return {k: _finish(b, *buffers) for k, buffers in outputs.items()}


def forecasts(batch, theta, once, fixed, update):
    """Return S, O, F, B, M, D, U as target-free sketch_law.Forecast objects.

    The arrays theta, once, fixed and update use the frozen competition API.
    M updates only listed mass. D updates only the conditional proportions
    over the listed words. Both change the input to the second transition
    under U's fitted weights. Each final forecast normalizes independently.
    """
    b = batch
    law._check(isinstance(b, law.Batch) and b.X.ndim == 2 and b.X.shape[1] == 40,
               "expected 40-feature Batch")
    law._check((b.ptr[1:] > b.ptr[:-1]).all(), "empty candidate list")
    law._logp(b.logp, len(b.words))
    if b._top is not None:
        # Exclude a NaN maximum before greedy comparisons. A missing residual
        # competitor has one explicit sentinel in the frozen ranking contract.
        law._logp(b._high, b.n)
        missing = (b._other == -1) & np.isneginf(b._other_lp) & (b._rest == 0.)
        valid = (b._other >= 0) & np.isfinite(b._other_lp) & (b._other_lp <= b._high)
        law._check((missing | valid).all(), "invalid residual ranking")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            _mass(b._sum(np.exp(b.logp)))
            original = {
                "S": law.predict(b, theta),
                "O": _predict(b, theta, once, "once"),
                "F": _predict(b, theta, fixed, "fixed"),
                "B": _predict(b, theta, update, "fixed"),
                "U": _predict(b, theta, update, "update"),
            }
            for f in original.values():
                _check_forecast(b, f)
            crossed = _cross(b, theta, update)
            for f in crossed.values():
                _check_forecast(b, f)
            for k in ("B", "U"):
                _match(original[k], crossed[k])
    except FloatingPointError as exc:
        raise ValueError("unsafe pool arithmetic") from exc
    return {k: original[k] if k in original else crossed[k] for k in "SOFBMDU"}
