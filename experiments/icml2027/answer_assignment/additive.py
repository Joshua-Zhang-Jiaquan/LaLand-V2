"""Within-family log-score interaction diagnostic. No I/O or inference.

The four cells have x,y coordinates 00, 01, 10, 11. Each column is one
digit. The additive projection removes its contrast along (+1,-1,-1,+1).
Any four row offsets are mapped to four other digit-independent offsets.
They cancel under within-row normalization and in the assignment likelihood.
The held rows are four separate reconstructions using the other three cells.
Their joint assignment score is a diagnostic on those recombined predictions.
"""

from math import exp, expm1, fsum, log1p

from . import parts


def _transform(t):
    projected, held = [], []
    for i in range(4):
        # If r is this cell's signed interaction, projected = live - r
        # and held = projected - 3r. Compute held without touching live[i].
        neighbors = list(zip(t[i ^ 1], t[i ^ 2], t[i ^ 3], strict=True))
        held.append(tuple(fsum((a, b, -c)) for a, b, c in neighbors))
        projected.append(tuple(
            fsum((v, v, v, a, b, -c)) / 4
            for v, (a, b, c) in zip(t[i], neighbors, strict=True)
        ))
    return tuple(projected), tuple(held)


def _normalize(row):
    peak = max(row)
    first = row.index(peak)
    shifted = tuple(v - peak for v in row)
    z = log1p(fsum(exp(v) for j, v in enumerate(shifted) if j != first))
    return tuple(v - z for v in shifted)


def _term(p, q):
    """One nonnegative term of KL, using normalized log probabilities.

    Sum P log(P/Q) - P + Q to avoid cancellation between digits. The
    correction sums to zero. Avoid exp(q-p) when Q is much larger.
    """
    d = q - p
    if abs(d) < 1e-4:
        return exp(p) * d**2 * (0.5 + d * (1 / 6 + d * (1 / 24 + d / 120)))
    if d > 1:
        return exp(q) * (1 - (1 + d) * exp(-d))
    return exp(p) * (expm1(d) - d)


def measure(table, labels):
    """Return flat scalar statistics with live_, projected_ and held_ prefixes.

    kl is mean KL(live || path), digit_nll and digit_credit are means over
    the four rows conditional on ten digits. assignment_nll is joint over
    the family given a bijection onto the four labels. assignment_credit
    splits exact ties like digit_credit. Credits are fractions, losses nats.

    Input scores are finite FP32-range digit log scores, with row offsets
    allowed. The caller validates the original vocabulary probabilities.
    """
    if (type(labels) is not tuple or len(labels) != 4
            or not all(type(v) is int and 0 <= v < 10 for v in labels)
            or len(set(labels)) != 4):
        raise ValueError("expected four distinct digit indices in prompt order")
    if (type(table) not in (tuple, list) or len(table) != 4 or not all(
        type(row) in (list, tuple) and len(row) == 10
        and all(type(v) in (int, float) and -parts._MAX <= v <= parts._MAX for v in row)
        for row in table
    )):
        raise ValueError("expected four rows of ten finite FP32-range scores")

    t = tuple(tuple(map(float, row)) for row in table)
    reference = tuple(map(_normalize, t))
    result = {}
    for name, path in zip(("live_", "projected_", "held_"), (t, *_transform(t)), strict=True):
        normalized = tuple(map(_normalize, path))
        result[name + "kl"] = fsum(
            _term(p, q) for a, b in zip(reference, normalized, strict=True)
            for p, q in zip(a, b, strict=True)
        ) / 4
        result[name + "digit_nll"] = -fsum(row[j] for row, j in zip(normalized, labels, strict=True)) / 4
        # The raw scores retain exact ties before subtraction of the normalizer.
        result[name + "digit_credit"] = fsum(
            1 / row.count(row[j]) if row[j] == max(row) else 0.0
            for row, j in zip(path, labels, strict=True)
        ) / 4
        matched = parts.measure([[row[j] for j in labels] for row in path])
        for key in ("assignment_nll", "assignment_credit"):
            result[name + key] = matched[key]
    return result
