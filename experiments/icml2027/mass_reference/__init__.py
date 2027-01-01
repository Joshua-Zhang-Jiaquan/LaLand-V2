"""Independent probability-space audit for a 256-token mass-floor episode."""

from collections import Counter
from decimal import Context, Decimal, localcontext
from math import log, log1p

import numpy as np

N = 256
POLICIES = ("buffer", "full", "uncapped", "cap", "half", "proposal")
ZERO, ONE = Decimal(0), Decimal(1)


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _winners(row, ids, stop, cut):
    """Validate each supplied predecessor and extend it from scratch, then crop."""
    _check(len(row) <= 4, "more than four candidates")
    recent, all_matches = [], []
    prev = stop
    for item in row:
        _check(len(item) == 3 and all(type(v) is int or isinstance(v, np.integer)
                                     for v in item), "bad posting")
        pos, token, claimed = map(int, item)
        _check(4 <= pos < prev and int(ids[pos]) == token, "order or successor")
        prev = pos
        n = 0
        while n < min(16, pos) and ids[pos - n - 1] == ids[stop - n - 1]:
            n += 1
        _check(n == claimed and n >= 4, "wrong left match")
        all_matches.append((n, token))
        if pos - cut >= 4:
            recent.append((min(n, pos - cut), token))

    def select(matches):
        length = max((n for n, _ in matches), default=0)
        return Counter(y for n, y in matches if n == length)

    return select(recent), select(all_matches)


def _components(votes, odds):
    """P has key None. Each winner adds one vote, including repeated IDs."""
    if not votes:
        return {None: ONE}
    sparse = odds / (2 * (1 + odds))
    total = sum(votes.values())
    weights = {y: sparse * n / total for y, n in votes.items()}
    weights[None] = ONE - sparse
    _check(abs(sum(weights.values()) - 1) < Decimal("1e-120"), "lost probability")
    return weights


def _nll(prob):
    _check(0 < prob <= 1, "invalid observed probability")
    # Neural mass is at least 1/2, so NLL <= 500 + log(2) at conversion.
    return -log(float(prob)) if prob < Decimal("0.5") else -log1p(float(prob - 1))


def reference(postings, cut, ids, base):
    """Return six NLL paths and pre-outcome gap, proposal weight and allowance.

    Supply the full history with its final 256 IDs, and a fixed left boundary.
    The caller authenticates completeness of the newest-four query. This audit
    checks visibility, ID and exact left extent of each supplied posting.
    """
    ids, base = np.asarray(ids), np.asarray(base)
    start = len(ids) - N if ids.ndim == 1 else -1
    _check(
        len(postings) == N and type(cut) is int and 0 <= cut <= start - 4
        and ids.dtype in (np.uint32, np.int64) and ids.min() >= 0
        and base.shape == (N,) and base.dtype == np.float64
        and np.isfinite(base).all() and base.min() >= 0 and base.max() <= 500,
        "invalid episode or neural loss outside [0, 500]",
    )
    out = {k: np.empty(N, dtype=np.float64)
           for k in (*POLICIES, "gap", "alpha", "allowance")}
    # Direct products can span tens of thousands of decimal exponents. Even
    # after 256 worst-case halvings, the proposal retains over 45 guard digits.
    with localcontext(Context(prec=128)):
        limit = Decimal(2).sqrt().sqrt() - 1
        uncapped = cap = half = remaining = limit
        odds = [ONE, ONE]
        for i, row in enumerate(postings):
            votes = _winners(row, ids, start + i, cut)
            b, f = (_components(v, w) for v, w in zip(votes, odds, strict=True))
            d = max(ZERO, *(1 - f.get(k, ZERO) / v for k, v in b.items()))
            h = remaining / (1 + remaining)
            a = ONE if not d else min(ONE, h / (2 * d))
            out["gap"][i], out["alpha"][i] = float(d), float(a)
            out["allowance"][i] = log1p(float(remaining))

            # Only now use the accepted token and its neural probability.
            y = int(ids[start + i])
            p = (-Decimal.from_float(float(base[i]))).exp()
            left, right = (w[None] * p + w.get(y, ZERO) for w in (b, f))

            def mixture(weight):
                return (left + weight * right) / (1 + weight)

            proposal = (1 - a) * left + a * right
            observed = (left, right, mixture(uncapped), mixture(cap),
                        (left + mixture(half)) / 2, proposal)
            for k, prob in zip(POLICIES, observed, strict=True):
                out[k][i] = _nll(prob)

            ratio = right / left
            # Store r = exp(s)-1. The cap update simplifies to r*F/B,
            # avoiding loss of the entire residual if F/B is tiny.
            uncapped *= ratio
            cap = min(limit, cap * ratio)
            half = min(limit, half * (1 + ratio) / 2)
            remaining = min(limit, remaining + (1 + remaining) * a * (ratio - 1))
            _check(remaining > 0, "proposal exhausted its allowance")
            for j, v in enumerate(votes):
                if v:
                    vote = Decimal(v[y]) / sum(v.values())
                    odds[j] *= (p + vote) / (2 * p)
    return out
