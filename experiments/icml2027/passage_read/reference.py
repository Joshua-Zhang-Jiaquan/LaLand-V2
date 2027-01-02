"""Independent postings oracle and cumulative evidence check for passage reads."""

import math
from collections import Counter
from decimal import Decimal, localcontext

import numpy as np


def _check_ids(ids, lengths):
    if (type(ids) is not np.ndarray or ids.ndim != 1 or ids.size not in lengths
            or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 248070):
        raise ValueError("expected a vector of in-vocabulary integer IDs of the specified length")


class Reference:
    """Index only immutable opening blocks. Each read consumes one 128-ID query."""

    def __init__(self, opening):
        _check_ids(opening, (12288, 258048))
        blocks = opening.reshape(-1, 256)
        self._postings = {}
        for b, key in enumerate(blocks[:, :128]):
            for word in set(key.tolist()):
                self._postings.setdefault(word, []).append(b)
        self._values = blocks[:, 128:].astype(np.int32, copy=True)
        self._values.flags.writeable = False

    def read(self, query, *, rotated=False):
        """Return ranked blocks and scores, then a sorted empirical mixture of values."""
        _check_ids(query, (128,))
        if type(rotated) is not bool:
            raise ValueError("rotated must be a bool")
        votes = Counter()
        for word in set(query.tolist()):
            hits = self._postings.get(word)
            if hits:
                weight = (1 << 20) // len(hits)
                for b in hits[-4:]:
                    votes[b] += weight
        if not votes:
            return (), (), ()
        ranked = sorted(votes, key=lambda b: (votes[b], b), reverse=True)
        blocks = tuple(ranked[:4])
        scores = tuple(votes[b] for b in blocks)
        count = len(self._values)
        offset = count // 2 if rotated else 0
        numerators = Counter()
        for b, score in zip(blocks, scores):
            for word in self._values[(b + offset) % count].tolist():
                numerators[word] += score
        denominator = 128 * sum(scores)
        atoms = tuple((i, numerators[i] / denominator) for i in sorted(numerators))
        return blocks, scores, atoms


def _number(x):
    if not isinstance(x, (float, np.floating)) or not math.isfinite(x) or x < 0:
        raise ValueError("expected a finite nonnegative floating-point number")
    return Decimal.from_float(float(x))


def verify(safe, mass, actual):
    """Check 256 realized NLLs against differences of uniform-prior log evidence.

    A missing histogram gives all four paths the base likelihood. A present
    histogram with zero observed mass charges every nonzero rate for dilution.
    Check the realized cumulative regret against each prefix's best fixed rate.
    """
    if any(type(seq) is not tuple or len(seq) != 256 for seq in (safe, mass, actual)):
        raise ValueError("expected three tuples of length 256")
    base = tuple(map(_number, safe))
    with localcontext() as ctx:
        # Retain fractional digits even for very large cumulative NLLs.
        ctx.prec = 45 + max(0, max(x.adjusted() for x in base))
        rates = (Decimal(1) / 128, Decimal(1) / 32, Decimal(1) / 8)
        dilution = tuple(-(1 - r).ln() for r in rates)
        zero, log_four = Decimal(0), Decimal(4).ln()
        totals = [zero] * 4
        previous = observed = maximum = zero
        tolerance = Decimal("1e-9")
        for t, (nll, h, a) in enumerate(zip(base, mass, actual)):
            realized = _number(a)
            if h is None:
                increments = (nll,) * 4
            else:
                hist = _number(h)
                if hist > 1:
                    raise ValueError("histogram mass exceeds one")
                if hist == 0:
                    increments = (nll,) + tuple(nll + x for x in dilution)
                else:
                    p = (-nll).exp()
                    increments = (nll,) + tuple(-((1 - r) * p + r * hist).ln() for r in rates)
            totals = [x + y for x, y in zip(totals, increments)]
            best = min(totals)
            # Offset by the best path before exponentiating the four products.
            cost = best + log_four - sum((best - x).exp() for x in totals).ln()
            error = abs((cost - previous) - realized)
            if error > tolerance:
                raise ValueError(f"mixture loss drift at position {t}")
            maximum = max(maximum, error)
            observed += realized
            if observed - best > log_four + tolerance:
                raise ValueError(f"mixture regret exceeds log(4) at position {t}")
            previous = cost
        return float(maximum)
