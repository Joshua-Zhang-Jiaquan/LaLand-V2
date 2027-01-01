"""Exact small-bank references for nonnegative normalized linear reads.

Masses are per page and per feature, before mixing values. Python integers and
Fractions keep the reference independent of any floating-point kernel.
"""

from fractions import Fraction as F
from math import ceil, floor


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _positive(x):
    _require(type(x) in (int, F) and x > 0, "expected a positive rational")
    return F(x)


def _integer(n, low):
    _require(type(n) is int and n >= low, "bad dimension or exclusion count")
    return n


def count(n, width, heads, k, threshold, *, strict):
    """Number of distinct pages that can attain the threshold on one fixed bank.

    n excludes any permanently removed pages. width is *one* softmax half.
    strict applies only to strictly positive page features. The trace bound
    uses paired query features of equal total mass in the two halves.
    """
    _integer(n, 1)
    _integer(heads, 1)
    _integer(width, 2)
    _require(_integer(k, 0) < n and type(strict) is bool, "bad exclusion policy")
    tau = _positive(threshold)
    _require(tau <= 1, "threshold exceeds one")
    d = 2 * width
    per = ceil(1 / tau) - 1 if strict and n - k > 1 / tau else floor(1 / tau)
    feature = heads * d * (k + per)
    trace = heads * (d * k + floor((d - 1) / tau))
    return min(n, feature, trace)


def signs(exp_logits):
    """Unscaled phi from exact positive exponentials. The common scale cancels."""
    z = tuple(_positive(x) for x in exp_logits)
    _integer(len(z), 2)
    inverse = tuple(1 / x for x in z)
    a, b = sum(z), sum(inverse)
    return tuple(x / a for x in z) + tuple(x / b for x in inverse)


def _bank(rows, k):
    bank = tuple(tuple(_positive(x) for x in row) for row in rows)
    _require(_integer(k, 0) < len(bank), "empty background")
    d, rem = divmod(len(bank[0]), 2)
    _require(
        d >= 2 and not rem and all(len(row) == 2 * d for row in bank), "bad page shape"
    )
    return bank, d


def weights(rows, exp_logits, excluded=()):
    """One ordinary read. Excluded pages receive zero linear mass."""
    dropped = set(excluded)
    bank, d = _bank(rows, len(dropped))
    _require(all(type(i) is int and 0 <= i < len(bank) for i in dropped), "bad address")
    query = signs(exp_logits)
    _require(len(query) == 2 * d, "wrong query dimension")
    numerators = [
        F() if i in dropped else sum(x * q for x, q in zip(row, query, strict=True))
        for i, row in enumerate(bank)
    ]
    z = sum(numerators)
    return tuple(x / z for x in numerators)


def _caps(scores, k):
    # Exclude the largest k *other* scores, preserving the page being tested.
    ordered = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    leading = set(ordered[:k])
    tail = sum(scores[i] for i in ordered[k:])
    next_score = scores[ordered[k]]
    for i, x in enumerate(scores):
        yield x / (tail - next_score + x if i in leading else tail)


def envelope(rows, k=0, *, paired=True):
    """Exact supremum per page over arbitrary real logits and at most k exclusions.

    The paired case uses both signs of the same logit vector. With paired=False,
    allow arbitrary nonnegative feature weights. The maximizers may differ by page.
    Neither relaxation restricts logits to the trained model's attainable set.
    """
    bank, d = _bank(rows, k)
    _require(type(paired) is bool, "bad read mode")
    if paired:
        columns = (
            tuple(x[a] + x[d + b] for x in bank)
            for a in range(d)
            for b in range(d)
            if a != b
        )
    else:
        columns = zip(*bank, strict=True)
    best = [F()] * len(bank)
    for column in columns:
        for i, value in enumerate(_caps(column, k)):
            best[i] = max(best[i], value)
    return tuple(best)
