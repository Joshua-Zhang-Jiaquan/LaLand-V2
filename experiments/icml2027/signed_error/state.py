"""One causal, bounded state per document and control, using frozen offer probabilities."""

import numpy as np

MODES = ("L", "W", "Y", "P", "M")
_VOCAB = 248070
_MAX_OFFERS = 79
_MAX_N = 256
_MAX_D = 64
_DIRECTION_LIMIT = 4.000000001


def _width(mode, d, n):
    if type(mode) is not str or mode not in MODES:
        raise ValueError("unknown state mode")
    if type(d) is not int or not 1 <= d <= _MAX_D:
        raise ValueError("expected a dimension in 1..64")
    if type(n) is not int or not 1 <= n <= _MAX_N:
        raise ValueError("expected a suffix length in 1..256")
    # U, V and either the latest error, one vector, or a shifted vector,
    # the first error and the most recent key.
    if mode == "L":
        return 3
    return 3 + 2 * d if mode == "P" else 2 + d


def storage(mode, d=64, n=256):
    """Reserved state payload in bytes for a single path across n rows of width d.

    Includes a direct int16 ID map and up to 79n FP64 records. Excludes inputs,
    returned features, transient row calculations and Python/array headers.
    """
    width = _width(mode, d, n)
    return 2 * _VOCAB + 8 * _MAX_OFFERS * n * width


def _array(name, x, dtype, rank):
    if type(x) is not np.ndarray or x.dtype != dtype or x.ndim != rank:
        raise ValueError(f"{name} must be a rank-{rank} {np.dtype(dtype)} array")


def _validate(keys, directions, labels, ptr, words, probs, mode):
    _array("keys", keys, np.float64, 2)
    _array("directions", directions, np.float64, 2)
    _array("labels", labels, np.int32, 1)
    _array("ptr", ptr, np.int32, 1)
    _array("words", words, np.int32, 1)
    _array("probs", probs, np.float64, 1)
    n, d = keys.shape
    width = _width(mode, d, n)
    if directions.shape != (n, d) or labels.shape != (n,) or ptr.shape != (n + 1,):
        raise ValueError("inconsistent suffix dimensions")
    if words.shape != probs.shape or ptr[0] != 0 or ptr[-1] != len(words):
        raise ValueError("row splits must cover the offers and their probabilities")
    sizes = np.diff(ptr.astype(np.int64))
    if np.any((sizes < 0) | (sizes > _MAX_OFFERS)):
        raise ValueError("expected 0..79 offers per row")
    for x in (keys, directions):
        if not np.isfinite(x).all() or np.any(np.abs(x) > _DIRECTION_LIMIT):
            raise ValueError("nonfinite or out-of-bounds vector")
    k = np.sqrt(np.einsum("ij,ij->i", keys, keys))
    if np.any(np.any(keys != 0, axis=1) & ((k < 1 - 1e-10) | (k > 1 + 1e-10))):
        raise ValueError("each key must be unit length or exactly zero")
    if np.any(np.sqrt(np.einsum("ij,ij->i", directions, directions)) > _DIRECTION_LIMIT):
        raise ValueError("direction too long")
    if np.any((words < 0) | (words >= _VOCAB)):
        raise ValueError("offer outside vocabulary")
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("invalid probability")
    return width


def trace(keys, directions, labels, ptr, words, probs, mode):
    """Return FP64 features [offers, 3] before each accepted int32 label.

    Each distinct word in a row receives one offer. Missing words incur no
    writes, including a label outside the list. W writes negative probability,
    Y writes hits, and M writes the signed residual. L uses only the latest
    residual in column three. P cyclically shifts each word's past keys.
    Every invocation starts empty. Probabilities are absolute frozen masses.
    """
    with np.errstate(under="ignore"):
        width = _validate(keys, directions, labels, ptr, words, probs, mode)
        n, d = keys.shape
        # 79 * 256 = 20224 live slots at most. Slot assignment uses only past and current offers.
        index = np.full(_VOCAB, -1, dtype=np.int16)
        records = np.zeros((n * _MAX_OFFERS, width), dtype=np.float64)
        used = 0
        out = np.empty((len(words), 3), dtype=np.float64)
        for t in range(n):
            block = slice(ptr[t], ptr[t + 1])
            ids, p = words[block], probs[block]
            if len(set(ids.tolist())) != len(ids) or p.sum() > 1 + 1e-12:
                raise ValueError("repeated word or excessive mass in a row")

            # Gather old records. Newly encountered words read zeros.
            slots = index[ids]
            fresh = slots < 0
            end = used + int(fresh.sum())
            slots[fresh] = np.arange(used, end, dtype=np.int16)
            row = records[slots]
            scale = np.sqrt(1 + row[:, 1])
            out[block, 0] = row[:, 0] / scale
            out[block, 1] = np.log1p(row[:, 1])
            if mode == "L":
                out[block, 2] = row[:, 2]
            else:
                vector = row[:, 2:2 + d]
                out[block, 2] = np.einsum("ij,j->i", vector, directions[t]) / scale

            # Only now accept the label and update the offered words.
            label = labels[t]
            if not 0 <= label < _VOCAB:
                raise ValueError("label outside vocabulary")
            if mode == "W":
                a = -p
            else:
                a = (ids == label).astype(np.float64)
                if mode != "Y":
                    a -= p
            row[:, 0] += a
            row[:, 1] += p * (1 - p)
            if mode == "L":
                row[:, 2] = a
            elif mode == "P":
                first, last = row[:, 2 + d], row[:, 3 + d:]
                first[fresh] = a[fresh]
                # Move the first residual onto the newest key. A fresh slot
                # has last == 0, so this also initializes the one-offer case.
                vector += a[:, None] * last + first[:, None] * (keys[t] - last)
                last[:] = keys[t]
            else:
                vector += a[:, None] * keys[t]
            records[slots] = row
            index[ids] = slots
            used = end
        return out
