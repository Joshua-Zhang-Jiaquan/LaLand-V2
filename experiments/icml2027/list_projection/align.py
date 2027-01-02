"""Align native and contextual prefix dictionaries before observation.

Inputs never contain a next-token target. Coordinates in the contextual
shortlist are ordinals in the prefix dictionary, whereas a bounded
proposal carries vocabulary IDs. Preserve the difference explicitly.
"""

import numpy as np


def _check(ok, label):
    if not ok:
        raise ValueError(label)


def _integer(x, dim):
    return type(x) is np.ndarray and x.ndim == dim and x.dtype.kind in "iu"


def _frame(size, width):
    _check(_integer(size, 1) and size.size > 0 and np.all((size > 0) & (size <= width)),
           "invalid prefix lengths")
    _check(np.all(size[1:] >= size[:-1]) and np.all(size[1:] - size[:-1] <= 1),
           "expected successive prefix forecasts")
    return np.arange(width)[None, :] < size[:, None]


def assemble(logp, size, unseen, slots, posterior, remainder):
    """Return p, q, p_new, q_new in the order required by project.

    The posterior has an unseen pool at column zero, one atom per
    shortlist slot and the remaining known pool in its last column.
    The latter pool is already distributed over individual known IDs
    in remainder. Padding slots use negative ordinals and zero mass.
    """
    _check(type(logp) is np.ndarray and logp.ndim == 2 and
           logp.dtype in (np.float32, np.float64), "invalid native dictionary")
    n, width = logp.shape
    active = _frame(size, width)
    _check(n == size.size and _integer(slots, 2) and slots.shape[0] == n,
           "misaligned slots")
    for x, shape in ((unseen, (n,)), (posterior, (n, slots.shape[1]+2)),
                     (remainder, (n, width))):
        _check(type(x) is np.ndarray and x.shape == shape and x.dtype == np.float64
               and np.isfinite(x).all() and np.all(x >= 0), "invalid probability")
    _check(np.isfinite(logp[active]).all() and np.isneginf(logp[~active]).all(),
           "invalid dictionary mask")
    _check(np.all(remainder[~active] == 0), "future remainder")
    valid = slots >= 0
    row, col = np.nonzero(valid)
    key = slots[row, col]
    _check(np.all(key < size[row]), "unavailable ordinal")
    cells = row * width + key.astype(np.int64)
    _check(len(np.unique(cells)) == len(row), "duplicate slot")
    _check(np.all(remainder[row, key] == 0) and
           np.all(posterior[:, 1:-1][~valid] == 0), "overlapping or padded mass")
    _check(np.all(np.abs(remainder.sum(1) - posterior[:, -1]) <= 1.e-10)
           and np.all(np.abs(posterior.sum(1) - 1.) <= 1.e-10),
           "contextual masses disagree")
    p = np.exp(logp, where=active, dtype=np.float64, out=np.zeros_like(remainder))
    q = remainder.copy()
    q[row, key] = posterior[row, col+1]
    for a, v in ((p, unseen), (q, posterior[:, 0])):
        _check(np.all(a[active] > 0) and np.all(v > 0)
               and np.all(np.abs(a.sum(1) + v - 1.) <= 1.e-10),
               "incomplete or unnormalized support")
    return p, q, unseen.copy(), posterior[:, 0].copy()


def repeated_list(dictionary, size, ptr, words):
    """Build a Boolean mask for first-seen ordinals in the bounded proposal.

    Only committed entries are inserted. A leading native token can occur
    later in the text without being eligible for the current projection.
    """
    _check(_integer(dictionary, 1) and _integer(ptr, 1) and _integer(words, 1),
           "invalid dictionary, row offsets or proposal")
    active = _frame(size, len(dictionary))
    _check(ptr.shape == (len(size)+1,) and ptr[0] == 0 and ptr[-1] == len(words)
           and np.all(ptr[1:] >= ptr[:-1]) and np.all(words >= 0), "invalid proposal")
    result = np.zeros_like(active)
    index = {}
    for i, stop in enumerate(size):
        for j in range(len(index), int(stop)):
            key = int(dictionary[j])
            _check(key >= 0 and key not in index, "invalid first-seen entry")
            index[key] = j
        ids = words[ptr[i]:ptr[i+1]].tolist()
        _check(len(set(ids)) == len(ids), "duplicate candidate ID")
        for token in ids:
            if token in index:
                result[i, index[token]] = True
    _check(not np.any(result & ~active), "outside prefix")
    return result
