"""Direct prefix systems and a separate chronological occurrence list for auditing."""

from collections import defaultdict

import numpy as np

from prefix_ridge import _array, _need, _words

__all__ = ("verify",)
_START, _WIDTH, _D = 16128, 16384, 64
_MODES = ("I0", "I1")
_TOL = 1.e-10


def _direct(gram, query, step):
    """Solve the two fixed-shift systems directly. Never read an updated inverse."""
    eye = np.eye(_D)
    scale = _D / (_START + step)
    exact = np.linalg.solve(.25 * eye + scale * gram, query)
    frozen = gram + 63. * eye
    raw = np.linalg.solve(frozen, query)
    extra = np.linalg.solve(frozen, raw)
    return exact, raw / scale, (raw - step / 256. * extra) / scale


def _by_word(which, keys, rows, z):
    """Rebuild every word's signal from all currently visible occurrences."""
    result = np.zeros((len(rows), 3), dtype=np.float64)
    for i, word in enumerate(rows):
        places = which.get(int(word))
        if places:
            products = keys[places] @ z
            value = np.sum(products, dtype=np.longdouble)
            result[i] = value / np.sqrt(len(places)), value / len(places), products[-1]
    return result


def verify(x, words, ptr, ids, readings):
    """Check the relative bound and all three signals at every step for each arm.

    Supply both diagnostic outputs as a dictionary of (signals, directions).
    The reference is deliberately outside all measured time intervals.
    """
    x = _array(x, np.float64, 2)
    words = _words(words, _WIDTH)
    ptr = _array(ptr, np.int32, 1)
    ids = _words(ids)
    _need(x.shape == (_WIDTH, _D) and ptr.shape == (257,) and ptr[0] == 0
          and ptr[-1] == len(ids) and (np.diff(ptr) >= 0).all(), "invalid reference geometry")
    norm = np.linalg.norm(x, axis=1)
    _need(np.all((abs(norm - 1.) <= 1.e-12) | ~x.any(1)), "invalid query or key")
    _need(type(readings) is dict and set(readings) == set(_MODES), "require both paths")
    for signals, directions in readings.values():
        _need(_array(signals, np.float64, 2).shape == (len(ids), 3)
              and _array(directions, np.float64, 2).shape == (256, _D)
              and np.isfinite(signals).all() and np.isfinite(directions).all(),
              "missing or invalid measurements")
    which = defaultdict(list)
    for j in range(_START):
        which[int(words[j])].append(j)
    gram = x[:_START].T @ x[:_START]
    zero = 0
    audit = {k: dict(direction=0., signal=0., relative=0., excess=0.) for k in _MODES}
    for i in range(256):
        j = _START + i
        q = x[j]
        z, *directions = _direct(gram, q, i)
        length = float(np.linalg.norm(z))
        sl = slice(ptr[i], ptr[i + 1])
        listed = ids[sl]
        _need(len(set(listed)) == len(listed), "duplicate candidate")
        empty = not q.any()
        _need((length == 0.) == empty, "invalid direction scale")
        zero += int(empty)
        for power, (mode, expected) in enumerate(zip(_MODES, directions, strict=True), 1):
            signal, series = readings[mode]
            vector = series[i]
            if empty:
                _need(not vector.any() and not signal[sl].any(), "nonzero result for zero key")
            relative = float(np.linalg.norm(vector - z)) / length if length else 0.
            excess = max(0., relative - (i / _START)**power)
            error = float(np.max(abs(vector - expected)))
            truth = _by_word(which, x, listed, expected)
            gap = float(np.max(abs(truth - signal[sl]), initial=0.))
            _need(max(error, gap, excess) <= _TOL, "inverse failed direct checks or bound")
            for field, value in (("direction", error), ("signal", gap),
                                 ("relative", relative), ("excess", excess)):
                audit[mode][field] = max(audit[mode][field], value)
        gram += q[:, None] * q[None, :]
        which[int(words[j])].append(j)
    return dict(maxima=audit, queries=256, listed=len(ids), zero=zero)
