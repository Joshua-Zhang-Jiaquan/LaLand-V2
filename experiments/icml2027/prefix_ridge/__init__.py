"""Prefix-only linear memory, with one or two conjugate gradient steps per query."""

import numpy as np

from sketch_index import LIMIT, VOCAB

MODES = ("one", "two", "full")
__all__ = ["MODES", "Memory", "normalize", "trace", "storage"]


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _array(x, dtype, ndim):
    _need(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
          and x.dtype == dtype and x.ndim == ndim, "unexpected input")
    return np.asarray(x)


def _words(ids, n=None):
    a = _array(ids, np.int32, 1)
    _need((n is None or len(a) == n) and (a >= 0).all() and (a < VOCAB).all(), "invalid IDs")
    return a


def _unit(x, d):
    x = _array(x, np.float64, 1)
    _need(len(x) == d and (not x.any() or abs(np.linalg.norm(x) - 1.) <= 1e-12),
          "expected a unit key or zero")
    return x


def normalize(address):
    """Take the clipped, standardized real address from Transform.apply, before binarization."""
    x = _array(address, np.float64, 2)
    _need(x.shape[1] > 0 and np.isfinite(x).all() and (np.abs(x) <= 4.).all(),
          "invalid clipped keys")
    # Use an explicit row reduction for both one-row and batched calls.
    n = np.sqrt(np.einsum("ij,ij->i", x, x, optimize=False))
    _need(((n != 0.) | ~x.any(1)).all(), "nonzero key underflow")
    return np.divide(x, n[:, None], out=np.zeros_like(x), where=n[:, None] != 0.)


def storage(d=64, capacity=VOCAB):
    """Persistent arrays only. The caller chooses its distinct-token capacity."""
    _need(type(d) is int and d >= 1 and type(capacity) is int and 1 <= capacity <= VOCAB,
          "invalid allocation")
    return 4 * VOCAB + 8 * d * d + (4 + 16 * d) * capacity


def _directions(q, gram, n, modes):
    d = len(q)
    scale = d / max(n, d)
    out = {}
    if "full" in modes:
        out["full"] = np.linalg.solve(.25 * np.eye(d) + scale * gram, q)
    if "one" in modes or "two" in modes:
        if not q.any():
            out.update({k: np.zeros_like(q) for k in modes if k != "full"})
            return out
        # Start at zero, where both the residual and initial direction equal q.
        gq = .25 * q + scale * (gram @ q)
        qq = q @ q
        alpha = qq / (q @ gq)
        v = alpha * q
        if "one" in modes:
            out["one"] = v
        if "two" in modes:
            r = q - alpha * gq
            rr = r @ r
            if rr > (16 * np.finfo(np.float64).eps)**2 * qq:
                p = r + (rr / qq) * q
                gp = .25 * p + scale * (gram @ p)
                v = v + (rr / (p @ gp)) * p
            out["two"] = v
    return out


class Memory:
    """Bounded state whose read never observes an uncommitted ID or mutates the prefix."""

    def __init__(self, d=64, capacity=VOCAB):
        expected = storage(d, capacity)
        self._d = d
        self._slot = np.full(VOCAB, -1, np.int32)
        self._count = np.zeros(capacity, np.int32)
        self._sum = np.zeros((capacity, d), np.float64)
        self._last = np.zeros_like(self._sum)
        self._gram = np.zeros((d, d), np.float64)
        self.n = self._used = 0
        _need(self.nbytes == expected, "incorrect capacity accounting")

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self._slot, self._count, self._sum, self._last, self._gram))

    @classmethod
    def prefill(cls, keys, words, extra=256):
        """Build from a committed prompt. Chunk the outer products, then give suffix writes room."""
        x = _array(keys, np.float64, 2)
        n, d = x.shape
        _need(0 <= n <= LIMIT and type(extra) is int and 0 <= extra <= LIMIT - n,
              "invalid prompt length")
        words = _words(words, n)
        idx, loc, count = np.unique(words, return_inverse=True, return_counts=True)
        loc = loc.reshape(-1)
        obj = cls(d, min(VOCAB, max(1, len(idx) + extra)))
        obj.n, obj._used = n, len(idx)
        obj._slot[idx] = np.arange(len(idx), dtype=np.int32)
        obj._count[:len(idx)] = count
        # Processing only the supplied prefix permits matrix products in prefill.
        for l in range(0, n, 1024):
            chunk = x[l:l+1024]
            _need((~chunk.any(1) | (np.abs(np.linalg.norm(chunk, axis=1) - 1.) <= 1e-12)).all(),
                  "unnormalized prompt")
            obj._gram += chunk.T @ chunk
            np.add.at(obj._sum, loc[l:l+1024], chunk)
        last = np.full(len(idx), -1, np.int32)
        np.maximum.at(last, loc, np.arange(n, dtype=np.int32))
        obj._last[:len(idx)] = x[last]
        return obj

    def append(self, key, word):
        x = _unit(key, self._d)
        _need((type(word) is int or isinstance(word, np.integer))
              and 0 <= word < VOCAB and self.n < LIMIT, "invalid write")
        i = int(self._slot[word])
        if i < 0:
            _need(self._used < len(self._count), "distinct-token capacity exhausted")
            i = self._used
            self._slot[word] = i
            self._used += 1
        self._gram += np.outer(x, x)
        self._sum[i] += x
        self._last[i] = x
        self._count[i] += 1
        self.n += 1

    def read(self, query, candidates, modes=("two",)):
        """Return v and three features for each listed word. Use one mode at inference."""
        q = _unit(query, self._d)
        ids = _words(candidates)
        _need(len(np.unique(ids)) == len(ids), "duplicated candidates")
        _need(isinstance(modes, tuple) and modes and all(type(m) is str and m in MODES for m in modes)
              and len(set(modes)) == len(modes), "unknown or repeated read mode")
        v = _directions(q, self._gram, self.n, modes)
        slot = self._slot[ids]
        seen = slot >= 0
        i = slot[seen]
        count = self._count[i]
        sums, last = self._sum[i], self._last[i]
        results = {}
        for mode in modes:
            z = v[mode]
            mass = sums @ z
            f = np.zeros((len(ids), 3), np.float64)
            f[seen, 0] = mass / np.sqrt(count.astype(np.float64))
            f[seen, 1] = mass / count
            f[seen, 2] = last @ z
            _need(np.isfinite(f).all() and np.isfinite(z).all(), "invalid read")
            results[mode] = (z, f)
        return results


def trace(keys, words, ptr, candidates, *, width=None, modes=MODES):
    """Read then commit at each final token. Crop only the *additional* association state."""
    keys = _array(keys, np.float64, 2)
    words = _array(words, np.int32, 1)
    _need(len(words) == len(keys), "unaligned token stream")
    ptr = _array(ptr, np.int32, 1)
    candidates = _array(candidates, np.int32, 1)
    n = len(ptr) - 1
    if width is None:
        width = len(words)
    _need(type(width) is int and 0 < n <= width <= len(words) <= LIMIT and ptr[0] == 0
          and ptr[-1] == len(candidates) and (ptr[1:] >= ptr[:-1]).all(), "invalid suffix")
    start = len(words) - n
    previous = slice(len(words) - width, start)
    state = Memory.prefill(keys[previous], words[previous], n)
    _need(isinstance(modes, tuple) and all(type(m) is str for m in modes), "invalid modes")
    out = {m: np.empty((len(candidates), 3), np.float64) for m in modes}
    for i, pos in enumerate(range(start, len(words))):
        rows = slice(int(ptr[i]), int(ptr[i + 1]))
        read = state.read(keys[pos], candidates[rows], modes)
        for mode in modes:
            out[mode][rows] = read[mode][1]
        state.append(keys[pos], words[pos])
    return out, state.nbytes
