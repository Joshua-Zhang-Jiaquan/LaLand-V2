"""Direct prefix checks for signed errors on a fixed ragged candidate list."""

from math import fsum

import numpy as np

__all__ = ("verify",)
_MODES = ("L", "W", "Y", "P", "M")
_VOCAB = 248070
_TOL = 1.e-10


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _array(value, dtype, ndim):
    _require(isinstance(value, np.ndarray) and not np.ma.isMaskedArray(value)
             and value.dtype == dtype and value.ndim == ndim, "wrong array type or rank")
    return np.asarray(value)


def _vectors(keys, directions):
    q = _array(keys, np.float64, 2)
    v = _array(directions, np.float64, 2)
    n, d = q.shape
    _require(1 <= n <= 256 and 1 <= d <= 64 and v.shape == q.shape, "invalid vector geometry")
    _require(np.isfinite(q).all() and np.isfinite(v).all()
             and (np.abs(q) <= 1. + _TOL).all() and (np.abs(v) <= 4.000000001).all(),
             "invalid vector component")
    with np.errstate(under="ignore"):
        # A tiny nonzero vector whose squared norm underflows is still nonzero.
        _require((~q.any(axis=1) | (np.abs(np.linalg.norm(q, axis=1) - 1.) <= _TOL)).all(),
                 "expected a normalized or zero key")
        _require((np.linalg.norm(v, axis=1) <= 4.000000001).all(), "direction too long")
    return q, v


def _offers(labels, ptr, words, probs, n):
    y = _array(labels, np.int32, 1)
    ptr = _array(ptr, np.int32, 1)
    w = _array(words, np.int32, 1)
    p = _array(probs, np.float64, 1)
    _require(len(y) == n and len(ptr) == n+1 and len(p) == len(w) <= 79*n
             and ptr[0] == 0 and ptr[-1] == len(w) and (ptr[1:] >= ptr[:-1]).all()
             and (np.diff(ptr) <= 79).all(), "invalid offer geometry")
    _require(all((a >= 0).all() and (a < _VOCAB).all() for a in (y, w)), "invalid token ID")
    _require(np.isfinite(p).all() and (p >= 0.).all() and (p <= 1.).all()
             and all(fsum(p[a:b]) <= 1. + 1.e-12 for a, b in zip(ptr[:-1], ptr[1:], strict=True)),
             "invalid listed probabilities")
    return y, ptr, w, p


def _chronology(ptr, words):
    # Stable sorting gives a chronological run for each ID even when lists are unsorted.
    order = np.argsort(words, kind="stable")
    times = np.repeat(np.arange(len(ptr)-1), np.diff(ptr))[order]
    boundary = np.ones(len(words), dtype=bool)
    boundary[1:] = words[order[1:]] != words[order[:-1]]
    _require((boundary[1:] | (times[1:] > times[:-1])).all(), "duplicate word in one offer")
    slots = np.arange(len(words))
    prior = slots - np.maximum.accumulate(np.where(boundary, slots, 0))
    return order, times, prior


def _expected(keys, directions, labels, words, probs, order, times, prior):
    expected = {k: np.zeros((len(words), 3)) for k in _MODES}
    depth = int(prior.max(initial=0))
    if not depth:
        return expected

    # Evaluate v·B by linearity. Only strictly earlier keys enter each row.
    dots = np.full((len(keys), len(keys)), np.nan)
    for t in range(1, len(keys)):
        dots[t, :t] = keys[:t] @ directions[t]

    # At a fixed depth m each word occurs at most once. Hence each matrix
    # of earlier offers has at most len(words) elements, even at depth 255.
    for m in range(1, depth+1):
        now = np.flatnonzero(prior == m)
        past = now[:, None] + np.arange(-m, 0)
        old = order[past]
        old_time = times[past]
        dest = order[now]
        p = probs[old]
        accepted = (labels[old_time] == words[old]).astype(np.float64)
        signed = accepted - p
        variance = np.sum(p * (1. - p), axis=1)
        scale = np.sqrt(1. + variance)
        common = np.log1p(variance)
        similarity = dots[times[now, None], old_time]
        for name, weights in (("W", -p), ("Y", accepted), ("M", signed)):
            a = expected[name]
            a[dest, 0] = weights.sum(axis=1) / scale
            a[dest, 1] = common
            a[dest, 2] = (weights * similarity).sum(axis=1) / scale
        for name in ("L", "P"):
            expected[name][dest, :2] = expected["M"][dest, :2]
        expected["L"][dest, 2] = signed[:, -1]
        # Each history wraps independently. The first error gets the last
        # prior key, then every subsequent error gets its predecessor's key.
        cyclic = np.roll(similarity, 1, axis=1)
        expected["P"][dest, 2] = (signed * cyclic).sum(axis=1) / scale
    return expected


def _gap(x, y, name):
    error = float(np.max(np.abs(x - y), initial=0.))
    _require(error <= _TOL, f"{name} discrepancy")
    return error


def verify(keys, directions, labels, ptr, words, probs, observations):
    """Verify a single suffix. Return only aggregate errors and history support.

    Eligible offers have at least two earlier offers of the same word.
    Offers count even when the word had zero mass or was never accepted.
    Scratch scales with the number of offers plus the square of the suffix
    length. Each earlier offer is gathered directly for each later one.
    """
    q, v = _vectors(keys, directions)
    y, ptr, w, p = _offers(labels, ptr, words, probs, len(q))
    _require(type(observations) is dict and set(observations) == set(_MODES)
             and all(type(k) is str for k in observations), "wrong set of signals")
    seen = {}
    for name in _MODES:
        a = _array(observations[name], np.float64, 2)
        _require(a.shape == (len(w), 3) and np.isfinite(a).all(), "invalid observed signals")
        _require(not a[:ptr[1]].any(), "nonzero initial state")
        seen[name] = a

    order, times, prior = _chronology(ptr, w)
    with np.errstate(under="ignore"):
        expected = _expected(q, v, y, w, p, order, times, prior)
        maximum = max(_gap(seen[k], expected[k], k) for k in _MODES)
        for j in (0, 2):
            parts = seen["W"][:, j] + seen["Y"][:, j]
            maximum = max(maximum, _gap(seen["M"][:, j], parts, "signed decomposition"))
        early = order[prior < 2]
        maximum = max(maximum, _gap(seen["P"][early], seen["M"][early], "early cycle"))
    eligible = prior >= 2
    return dict(maximum=maximum, active=int(np.count_nonzero(prior == 0)),
                eligible_entries=int(eligible.sum()),
                eligible_rows=int(np.unique(times[eligible]).size))
