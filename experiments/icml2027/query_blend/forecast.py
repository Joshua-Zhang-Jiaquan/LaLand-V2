"""NumPy oracle for the contextual, sparse and 75/25 grouped token forecasts."""

import numpy as np

__all__ = ["assess"]
_TOL = 5e-6
_NAMES = ("contextual", "sparse", "mix")


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _array(x, kind, shape):
    _need(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
          and x.dtype.kind in kind and (kind != "f" or x.dtype.itemsize in (4, 8))
          and x.shape == shape, "wrong array shape or dtype")
    return np.asarray(x)


def _width(x):
    _need(isinstance(x, np.ndarray) and x.ndim == 2, "expected a matrix")
    return x.shape[1]


def _mass(x):
    row = np.asarray(x, dtype=np.float64)
    _need(np.isfinite(row).all() and (row >= 0.).all(), "negative or nonfinite mass")
    return row


def _law(known, groups):
    _need(abs(known.sum() + groups.sum() - 1.) <= _TOL, "unnormalized forecast")


def _winner(known, ids, maxima, top):
    # Known ties use ordinal order. The unobserved side wins exact cross ties.
    best = int(np.argmax(known)) if known.size else None
    if maxima.size:
        peak = maxima.max()
        if best is None or peak >= known[best]:
            return int(top[maxima == peak].min())
    return int(ids[best])


def _log(value):
    return np.log(value) if value > 0. else -np.inf


def assess(native, ids, rest, peak, top, words, scale, position, valid, probs,
           label, fresh, base, gold):
    """Return {name: (FP64 loss in nats, Boolean hit)} for each forecast.

    Known columns are in first-occurrence order. Unseen groups supply absolute
    native mass and maxima, with one common contextual multiplier per group.
    Sparse column zero mixes in native, subsequent columns copy past ordinals.
    Exactly one of label and fresh is active. Accumulate in FP64, retain the
    supplied mass within 5e-6, and give a zero-probability target infinite loss.
    """
    v, g, k = map(_width, (native, rest, position))
    t = len(native)
    _need(t > 0 and v+g > 0, "empty forecast")
    native, words = (_array(a, "f", (t, v)) for a in (native, words))
    rest, peak, scale = (_array(a, "f", (t, g)) for a in (rest, peak, scale))
    ids = _array(ids, "iu", (v,))
    top = _array(top, "iu", (t, g))
    position = _array(position, "iu", (t, k))
    valid = _array(valid, "b", (t, k))
    probs = _array(probs, "f", (t, k+1))
    label, fresh, gold = (_array(a, "iu", (t,)) for a in (label, fresh, gold))
    base = _mass(_array(base, "f", (t,)))
    _need((base <= 1.+_TOL).all(), "invalid target probability")
    index = {int(word): j for j, word in enumerate(ids)}
    _need(len(index) == v and (ids >= 0).all() and (gold >= 0).all(), "invalid word IDs")
    result = {name: (np.empty(t), np.empty(t, bool)) for name in _NAMES}
    for i in range(t):
        n, w, r, h, s, p = (_mass(a[i]) for a in (native, words, rest, peak, scale, probs))
        idx = position[i, valid[i]]
        _need(((idx >= 0) & (idx < v)).all() and (p[1:][~valid[i]] == 0.).all(),
              "invalid sparse position or padding mass")
        _need(abs(p.sum()-1.) <= _TOL, "unnormalized sparse posterior")
        copied = np.bincount(idx.astype(np.intp), weights=p[1:][valid[i]], minlength=v)
        active = r > 0.
        best = top[i]
        _need(np.array_equal(h > 0., active) and (h <= r+_TOL).all()
              and (best >= -1).all() and (best[active] >= 0).all(), "invalid group maximum")
        # A future known ID may still be unseen in this row. Check only current support.
        winners = {int(best[j]): int(j) for j in np.flatnonzero(active)}
        _need(len(winners) == int(active.sum()), "word in multiple unseen groups")
        proposed = set(map(int, idx))
        for word in winners:
            col = index.get(word)
            _need(col is None or (n[col] == w[col] == 0. and col not in proposed),
                  "overlapping known and unseen support")

        _law(n, r)
        with np.errstate(over="ignore", under="ignore"):
            sparse = p[0]*n + copied
            mix = .75*w + .25*sparse
            context_rest, sparse_rest = s*r, p[0]*r
            context_max, sparse_max = s*h, p[0]*h
            mix_max = .75*context_max + .25*sparse_max
            _law(w, context_rest)
            _law(sparse, sparse_rest)
            _law(mix, .75*context_rest + .25*sparse_rest)
        _need(np.isfinite(mix_max).all() and (context_max <= context_rest+_TOL).all(),
              "inconsistent scaled maximum")
        guesses = (_winner(w, ids, context_max, best), _winner(sparse, ids, sparse_max, best),
                   _winner(mix, ids, mix_max, best))

        y, a, b = int(gold[i]), int(label[i]), int(fresh[i])
        if 0 <= a < v and b == -1:
            _need(int(ids[a]) == y and y not in winners and abs(n[a]-base[i]) <= _TOL,
                  "invalid known target")
            lc = _log(w[a])
            ls = np.logaddexp(_log(p[0])+_log(n[a]), _log(copied[a]))
        else:
            _need(a == -1 and 0 <= b < g and active[b], "invalid target location")
            col = index.get(y)
            _need(col is None or (n[col] == w[col] == 0. and col not in proposed),
                  "fresh target already known")
            _need(base[i] <= h[b]+_TOL and winners.get(y, b) == b
                  and (abs(base[i]-h[b]) <= _TOL if int(best[b]) == y
                       else base[i]+h[b] <= r[b]+_TOL),
                  "invalid fresh target")
            lc, ls = _log(base[i])+_log(s[b]), _log(base[i])+_log(p[0])
        lm = np.logaddexp(_log(.75)+lc, _log(.25)+ls)
        for name, logp, guess in zip(_NAMES, (lc, ls, lm), guesses, strict=True):
            result[name][0][i] = -logp
            result[name][1][i] = guess == y
    return result
