"""Check one online sparse lookup for each prediction against the prior ordered scans."""

import math

import numpy as np

from history_guard import Reader


def require(ok):
    if not ok:
        raise ValueError("guarded input or support drift")


class Witness:
    """Compare only after the real index emits a result. Never supply its predictions."""

    def __init__(self, index, postings):
        self.index = index
        self.initial = index.position
        self.postings = postings
        self.done = 0
        self.pending = None

    def lookup(self):
        require(
            self.pending is None
            and self.position_ok()
            and self.done < len(self.postings)
        )
        live = self.index.lookup()
        require(live == self.postings[self.done])
        self.pending = live
        return live

    def position_ok(self):
        return self.index.position == self.initial + self.done

    def check_prediction(self, prediction, cut):
        require(self.pending is not None and self.position_ok())
        rows = self.pending
        full_length = max((length for _, _, length in rows), default=0)
        cropped = max(
            (min(length, pos - cut) for pos, _, length in rows if pos >= cut + 4),
            default=0,
        )
        require(prediction.admitted is (full_length > max(4, cropped)))
        ids = [i for i, _ in prediction.extra]
        require(ids == sorted(set(ids)) and set(ids) <= {i for _, i, _ in rows})
        weights = [prediction.neural] + [x for _, x in prediction.extra]
        require(
            len(weights) <= 5 and all(math.isfinite(x) and x <= 1e-12 for x in weights)
        )
        require(abs(math.fsum(map(math.exp, weights)) - 1.0) <= 2e-12)

    def append(self, token):
        require(self.pending is not None and self.position_ok())
        self.index.append(token)
        self.done += 1
        self.pending = None


def score(sequence, bases, postings, cut):
    """One fresh online reader per neural width and checkpoint. Inputs are validated upstream."""
    n = len(postings)
    require(
        isinstance(sequence, np.ndarray)
        and sequence.ndim == 1
        and sequence.dtype.kind in "iu"
        and isinstance(bases, np.ndarray)
        and bases.ndim == 3
        and bases.shape[-1] == n > 0
        and bases.dtype == np.float64
        and np.isfinite(bases).all()
        and bases.min() >= 0
        and type(cut) is int
        and 0 <= cut <= len(sequence) - n - 4
    )
    result = np.empty_like(bases)
    prefix = sequence[:-n].tolist()
    for key in np.ndindex(bases.shape[:-1]):
        reader = Reader(prefix, cut, n)
        index = Witness(reader.index, postings)
        reader.index = index
        for j in range(n):
            prediction = reader.predict()
            index.check_prediction(prediction, cut)
            # Target identity and its precomputed neural probability enter only now.
            token = int(sequence[len(prefix) + j])
            result[key][j] = reader.observe(token, float(bases[key][j]))
        require(
            index.position_ok()
            and index.done == n
            and index.pending is None
            and reader.remaining == 0
        )
    return result
