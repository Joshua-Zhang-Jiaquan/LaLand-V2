"""One fixed-shift inverse per prompt, followed by causal rank-one updates."""

import numpy as np

from prefix_ridge import LIMIT, VOCAB, Memory, _array, _need, _unit, _words

__all__ = ("trace",)

_N, _D, _SUFFIX = 16384, 64, 256
_START = _N - _SUFFIX
_SHIFT = _START / (4 * _D)


def _initialize(memory):
    """Replace the unscaled prompt Gram in its own storage. Use only _commit from here."""
    eye = np.eye(_D)
    inverse = np.linalg.solve(memory._gram + _SHIFT * eye, eye)
    memory._gram[:] = .5 * (inverse + inverse.T)


def _direction(inverse, q, n, step, correct):
    # Keep p unchanged for the subsequent write, including on the corrected arm.
    p = inverse @ q
    v = p - (step / (4 * _D)) * (inverse @ p) if correct else p
    return p, (n / _D) * v


def _commit(memory, key, word, p):
    """Same validated token write as Memory.append, replacing the matrix update only."""
    x = _unit(key, memory._d)
    _need((type(word) is int or isinstance(word, np.integer))
          and 0 <= word < VOCAB and memory.n < LIMIT, "invalid write")
    i = int(memory._slot[word])
    if i < 0:
        _need(memory._used < len(memory._count), "distinct-token capacity exhausted")
        i = memory._used
        memory._slot[word] = i
        memory._used += 1
    correction = np.outer(p, p)
    correction /= 1. + (x @ p)
    memory._gram -= correction
    memory._sum[i] += x
    memory._last[i] = x
    memory._count[i] += 1
    memory.n += 1


def trace(x, words, ptr, ids, mode, *, diagnose=False):
    """Emit one FP64 three-column array in candidate order for I0 or I1.

    Both modes use B = (Gram + 63 I)^-1. I1 also subtracts the first
    correction for the growing diagonal shift. With diagnose=True, return
    the signals and a separate (256, 64) copy of the directions actually used.
    """
    _need(type(mode) is str and mode in ("I0", "I1"), "expected I0 or I1")
    _need(type(diagnose) is bool, "expected a Boolean diagnostic flag")
    correct = mode == "I1"
    x = _array(x, np.float64, 2)
    words = _array(words, np.int32, 1)
    ptr = _array(ptr, np.int32, 1)
    ids = _words(ids)
    _need(x.shape == (_N, _D) and len(words) == _N and len(ptr) == _SUFFIX + 1
          and ptr[0] == 0 and ptr[-1] == len(ids) and (ptr[1:] >= ptr[:-1]).all(),
          "invalid suffix geometry")

    with np.errstate(over="ignore", under="ignore"):
        memory = Memory.prefill(x[:_START], words[:_START], _SUFFIX)
    _initialize(memory)
    out = np.zeros((len(ids), 3), np.float64)
    directions = np.empty((_SUFFIX, _D), np.float64) if diagnose else None
    for j, pos in enumerate(range(_START, _N)):
        rows = slice(int(ptr[j]), int(ptr[j+1]))
        listed = ids[rows]
        _need(len(np.unique(listed)) == len(listed), "duplicated candidates")
        q = _unit(x[pos], _D)
        p, z = _direction(memory._gram, q, memory.n, j, correct)

        slots = memory._slot[listed]
        seen = slots >= 0
        live = slots[seen]
        count = memory._count[live]
        mass = memory._sum[live] @ z
        f = out[rows]
        f[seen, 0] = mass / np.sqrt(count.astype(np.float64))
        f[seen, 1] = mass / count
        f[seen, 2] = memory._last[live] @ z
        if diagnose:
            directions[j] = z
        _commit(memory, q, words[pos], p)
    return (out, directions) if diagnose else out
