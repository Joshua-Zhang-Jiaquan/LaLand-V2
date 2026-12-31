"""A quarter-bit prefix budget relative to the buffered posterior. Reference only."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import exp, fsum, isfinite, log, log1p

from suffix_cache.index import Index

BIT = log(2)
CAP = BIT / 4
BUFFER = exp(-CAP)
ALTERNATIVE = (1 - BUFFER) / 2
_LOG_PRIOR = (log(BUFFER), log(ALTERNATIVE), log(ALTERNATIVE))


def _lse(xs):
    peak = max(xs)
    return peak + log(fsum(exp(x - peak) for x in xs))


def _votes(row):
    best = max((n for _, _, n in row), default=0)
    count = Counter(y for _, y, n in row if n == best)
    return best, tuple((y, k / count.total()) for y, k in sorted(count.items()))


def _children(row, start):
    narrow = ((p, y, min(n, p - start)) for p, y, n in row if p >= start + 4)
    b, buffered = _votes(tuple(narrow))
    f, full = _votes(row)
    admitted = f > max(4, b)
    return (buffered, full, full if admitted else buffered), admitted


def _update(votes, token, base):
    """Accumulate the existing Q/P log update, retaining small terms on rare hits."""
    if not votes:
        return Fraction()
    hit = dict(votes).get(token)
    if not hit:
        return -Fraction(BIT)
    a = log(hit)
    z = base + a
    # A direct base + log(hit) - log(2) can erase both finite offsets.
    large = Fraction(base) + Fraction(a) if z > 0 else Fraction()
    return large + Fraction(log1p(exp(-abs(z)))) - Fraction(BIT)


@dataclass(frozen=True)
class Prediction:
    """Probability equals exp(neural) times the original distribution plus exp(extra)."""

    neural: float
    extra: tuple
    admitted: bool


def _forecast(evidence, children, admitted):
    # Common neural component plus the three Q paths. Center before casting
    # to float or adding the log priors, so a large common offset cancels.
    shift = max(0, *evidence)
    weights = [
        -float(shift),
        *(p + float(x - shift) for p, x in zip(_LOG_PRIOR, evidence, strict=True)),
    ]
    neural, extra = [weights[0]], {}
    for weight, votes in zip(weights[1:], children, strict=True):
        neural.append(weight - BIT if votes else weight)
        for token, mass in votes:
            extra.setdefault(token, []).append(weight - BIT + log(mass))
    norm = _lse(weights)
    return Prediction(
        _lse(neural) - norm,
        tuple((y, _lse(xs) - norm) for y, xs in sorted(extra.items())),
        admitted,
    )


class Reader:
    """Hold the crop fixed. Call predict before each observed token and neural NLL."""

    def __init__(self, prefix, start, targets):
        if type(start) is not int or not 0 <= start <= len(prefix) - 4:
            raise ValueError("invalid crop")
        if type(targets) is not int or targets < 1:
            raise ValueError("invalid suffix length")
        self.index = Index(max(16, len(prefix) + targets))
        for token in prefix:
            self.index.append(token)
        self.start = start
        self.remaining = targets
        self._odds = (Fraction(),) * 3
        self._pending = None

    def predict(self):
        if not self.remaining:
            raise ValueError("suffix complete")
        if self._pending is None:
            children, admitted = _children(self.index.lookup(), self.start)
            self._pending = (_forecast(self._odds, children, admitted), children)
        return self._pending[0]

    def observe(self, token, base):
        if self._pending is None:
            raise ValueError("prediction required")
        if type(token) is not int or token < 0 or not isfinite(base) or base < 0:
            raise ValueError("invalid observation")
        pred, children = self._pending
        terms = [pred.neural - base]
        extra = dict(pred.extra).get(token)
        if extra is not None:
            terms.append(extra)
        loss = -_lse(terms)
        if not isfinite(loss) or loss < -1e-12:
            raise ArithmeticError("invalid mixture probability")
        updated = tuple(
            x + _update(v, token, base) for x, v in zip(self._odds, children, strict=True)
        )
        self.index.append(token)
        self._odds = updated
        self._pending = None
        self.remaining -= 1
        return max(0.0, loss)
