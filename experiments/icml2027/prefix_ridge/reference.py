"""Small direct FP64 oracle for ridge queries over a committed token prefix."""

import numpy as np

__all__ = ("solve",)
_VOCAB = 248070


def _array(x, dtype, ndim):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.dtype != dtype or x.ndim != ndim):
        raise ValueError("wrong array type or rank")
    return np.asarray(x)


def _normalized(rows):
    if not np.isfinite(rows).all() or (np.abs(rows) > 1. + 1e-12).any():
        raise ValueError("invalid vector")
    # Detect a nonzero vector even if the sum of its squared entries underflows.
    with np.errstate(under="ignore"):
        lengths = np.linalg.norm(rows, axis=1)
    if (rows.any(axis=1) & (np.abs(lengths - 1.) > 1e-12)).any():
        raise ValueError("each vector must have unit norm or be zero")


def _vectors(keys, q):
    n, d = keys.shape
    if not q.any() or not keys.any():
        # A zero query has minimizer zero. A zero Gram matrix leaves only
        # the 1/4 ridge term, so every nonempty search span gives 4q.
        return 4*q, 4*q, 4*q
    g = .25 * np.eye(d) + (d / max(n, d)) * (keys.T @ keys)
    gq = g @ q
    basis, r = np.linalg.qr(np.column_stack((q, gq)), mode="reduced")

    def projected(b):
        # The small matrix remains positive definite in an orthonormal basis.
        return b @ np.linalg.solve(b.T @ g @ b, b.T @ q)

    one = projected(basis[:, :1])
    # When Gq is collinear with q, QR can complete the basis with an
    # arbitrary orthogonal column. Ignore it at roundoff scale.
    tiny = 8 * np.finfo(np.float64).eps * np.linalg.norm(gq)
    two = one.copy() if d == 1 or abs(r[1, 1]) <= tiny else projected(basis)
    return one, two, np.linalg.solve(g, q)


def solve(keys, words, query, candidates):
    """Return one, two and full solutions as (v, features) in candidate order.

    Pass only committed keys[:t] and words[:t]. Every row contributes to
    the Gram matrix, including words absent from the candidate list. Inputs
    are FP64 unit or zero vectors and int32 IDs. Candidate IDs are unique.
    For each seen ID the three columns score its summed keys divided by
    sqrt(count), its mean key, and its last key. A zero key still counts.
    Unseen IDs have three zeros. The ridge scale applies only to the Gram.
    """
    keys = _array(keys, np.float64, 2)
    words = _array(words, np.int32, 1)
    query = _array(query, np.float64, 1)
    candidates = _array(candidates, np.int32, 1)
    n, d = keys.shape
    if not d or len(words) != n or len(query) != d:
        raise ValueError("incompatible prefix and query dimensions")
    for ids in (words, candidates):
        if (ids < 0).any() or (ids >= _VOCAB).any():
            raise ValueError("token ID outside vocabulary")
    if np.unique(candidates).size != candidates.size:
        raise ValueError("candidate IDs must be unique")
    _normalized(keys)
    _normalized(query[None, :])

    out = {name: (v, np.zeros((len(candidates), 3), np.float64))
           for name, v in zip(("one", "two", "full"), _vectors(keys, query), strict=True)}
    for i, word in enumerate(candidates):
        indices = np.flatnonzero(words == word)
        count = len(indices)
        if count:
            total = keys[indices].sum(axis=0)
            last = keys[indices[-1]]
            for v, columns in out.values():
                value = v @ total
                columns[i] = value / np.sqrt(count), value / count, v @ last
    return out
