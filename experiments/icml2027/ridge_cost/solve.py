"""One causal ridge read per suffix position for a single selected solver."""

import numpy as np

from prefix_ridge import Memory, _array, _need, _unit, _words

__all__ = ("trace",)

_N, _D, _SUFFIX = 16384, 64, 256
_START = _N - _SUFFIX
_TOL2 = (16 * np.finfo(np.float64).eps)**2
_STEPS = {"C2": 2, "C4": 4, "E": 0}


def _direction(q, gram, n, steps):
    d = len(q)
    scale = d / max(n, d)
    if steps == 0:
        return np.linalg.solve(.25 * np.eye(d) + scale * gram, q)

    r = p = q
    rr = q @ q
    if rr == 0.:
        return np.zeros_like(q)
    stop = _TOL2 * rr
    history = np.empty((3, d)) if steps == 4 else None
    for step in range(1, steps + 1):
        gp = .25 * p + scale * (gram @ p)
        alpha = rr / (p @ gp)
        z = alpha * p if step == 1 else z + alpha * p
        if step == steps:
            break

        # Only C4 needs the normalized residuals to form directions 3 and 4.
        if history is not None:
            history[step-1] = r / np.sqrt(rr)
        r = r - alpha * gp
        if step >= 2:
            basis = history[:step]
            for _ in range(2):
                r -= (basis @ r) @ basis
        previous, rr = rr, r @ r
        if rr <= stop:
            break
        p = r + (rr / previous) * p
    return z


def trace(x, words, ptr, ids, mode):
    """Return the three FP64 signals on the given list for C2, C4 or E.

    Build one fresh full-prompt memory. Each of the 256 reads precedes
    the update with that row's key and accepted word, including empty lists.
    """
    _need(type(mode) is str and mode in _STEPS, "expected C2, C4 or E")
    steps = _STEPS[mode]
    x = _array(x, np.float64, 2)
    words = _array(words, np.int32, 1)
    ptr = _array(ptr, np.int32, 1)
    ids = _words(ids)
    _need(x.shape == (_N, _D) and len(words) == _N and len(ptr) == _SUFFIX + 1
          and ptr[0] == 0 and ptr[-1] == len(ids) and (ptr[1:] >= ptr[:-1]).all(),
          "invalid suffix geometry")

    # Use the same chronological FP64 reductions and distinct-word capacity
    # for all modes. Memory validates every prompt key and all accepted IDs.
    with np.errstate(over="ignore", under="ignore"):
        memory = Memory.prefill(x[:_START], words[:_START], _SUFFIX)
    out = np.zeros((len(ids), 3), np.float64)
    for j, pos in enumerate(range(_START, _N)):
        rows = slice(int(ptr[j]), int(ptr[j+1]))
        listed = ids[rows]
        _need(len(np.unique(listed)) == len(listed), "duplicated candidates")
        q = _unit(x[pos], _D)
        z = _direction(q, memory._gram, memory.n, steps)

        slots = memory._slot[listed]
        seen = slots >= 0
        live = slots[seen]
        count = memory._count[live]
        mass = memory._sum[live] @ z
        f = out[rows]
        f[seen, 0] = mass / np.sqrt(count.astype(np.float64))
        f[seen, 1] = mass / count
        f[seen, 2] = memory._last[live] @ z
        memory.append(q, words[pos])
    return out
