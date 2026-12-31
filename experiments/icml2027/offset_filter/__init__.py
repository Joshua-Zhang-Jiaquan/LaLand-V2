"""A causal distribution over continuation offsets on the frozen suffix index."""

from collections import Counter
from fractions import Fraction
from math import exp, expm1, fsum, isfinite, log, log1p

import numpy as np

from suffix_cache.engine import N, check, winners

_METHODS = ("offset", "uniform", "newest", "strength")
_FLAGS = ("changed_uniform", "changed_newest", "split")


def _integer(x):
    return (type(x) is int or isinstance(x, np.integer)) and x >= 0


def _changes(tokens, carried):
    """Compare pre-outcome token mass exactly for represented carry weights."""
    counts = Counter(tokens)
    if len(counts) <= 1:
        return False, False, False
    if not any(carried):
        return False, False, True
    # The common neural law and Q fallback cancel from both contrasts.
    # Compare before rounding sums or dividing by the number of postings.
    mass = Counter()
    for token, weight in zip(tokens, carried, strict=True):
        mass[token] += Fraction.from_float(weight)
    total = sum(mass.values())
    uniform = any(len(tokens) * mass[y] != count * total for y, count in counts.items())
    newest = mass[tokens[0]] != total
    return uniform, newest, True


def _nll(base, neural, sparse, unanimous):
    if not sparse:
        return base - log(neural)
    if unanimous:
        # Preserve tiny losses when P and all sparse sources agree.
        return -log1p(neural * expm1(-base))
    return -float(np.logaddexp(log(neural) - base, log(sparse)))


def score(base, observed, rows):
    """Score one 256-ID episode. Input rows must come from verified visible prefixes.

    Each row contains up to four (successor position, token, match length)
    tuples in reverse chronological order. Only offset updates the state.
    """
    p = np.asarray(base)
    check(
        p.shape == (N,) and p.dtype == np.float64 and len(observed) == len(rows) == N,
        "expected 256 aligned inputs",
    )
    out = {name: np.empty(N, dtype=np.float64) for name in _METHODS}
    out["carry"] = np.zeros(N, dtype=np.float64)
    out.update({name: np.zeros(N, dtype=bool) for name in _FLAGS})
    previous = {}
    for t in range(N):
        row = rows[t]
        check(
            isinstance(row, tuple)
            and len(row) <= 4
            and all(len(e) == 3 and all(_integer(x) for x in e) for e in row),
            "invalid posting",
        )
        selected = winners(row)
        positions = [int(e[0]) for e in selected]
        tokens = [int(e[1]) for e in selected]
        carried = [0.75 * previous.get(i - 1, 0.0) for i in positions]
        c = fsum(carried)
        check(0.0 <= c <= 0.75 + 1e-15, "invalid posterior")
        c = min(c, 0.75)
        out["carry"][t] = c
        uniform, newest, split = _changes(tokens, carried)
        out["changed_uniform"][t] = uniform
        out["changed_newest"][t] = newest
        out["split"][t] = split
        n = len(tokens)
        neural = (1 - c) / 2
        weights = [neural / n + a for a in carried]
        strength = 0.875 if n and selected[0][2] >= 5 else 0.5

        # The distributions, offsets and indicators above use no current target.
        token = observed[t]
        loss = float(p[t])
        check(_integer(token) and isfinite(loss) and loss >= 0.0, "invalid target")
        if not n:
            previous = {}
            for name in _METHODS:
                out[name][t] = loss
            continue

        hits = {
            i: w
            for i, x, w in zip(positions, tokens, weights, strict=True)
            if x == token
        }
        sparse = fsum(hits.values())
        share = len(hits) / n
        unanimous = len(hits) == n
        value = _nll(loss, neural, sparse, unanimous)
        out["offset"][t] = value
        out["uniform"][t] = (
            _nll(loss, neural, (neural + c) * share, unanimous) if uniform else value
        )
        out["newest"][t] = (
            _nll(loss, neural, neural * share + c * (tokens[0] == token), unanimous)
            if newest
            else value
        )
        out["strength"][t] = _nll(loss, 1 - strength, strength * share, unanimous)

        # If the sparse vote hits, the denominator is bounded below by 1/32.
        # Otherwise the source posterior is zero even when exp(-loss) underflows.
        if hits:
            probability = sparse + neural * exp(-loss)
            previous = {i: w / probability for i, w in hits.items()}
        else:
            previous = {}
    return out
