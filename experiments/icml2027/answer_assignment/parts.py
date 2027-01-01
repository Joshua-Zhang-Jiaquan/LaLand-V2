"""Post hoc assignment statistics for a single matched family. No model or archive I/O."""

from itertools import permutations
from math import exp, expm1, fsum, log, log1p

_EDGES = {"x": ((0, 2), (1, 3)), "y": ((0, 1), (2, 3))}
_MAX = float.fromhex("0x1.fffffep+127")  # finite range of captured FP32 scores


def _softplus(x):
    return max(x, 0.0) + log1p(exp(-abs(x)))


def _edge(t, i, j):
    a, b, c, d = t[i][i], t[i][j], t[j][j], t[j][i]
    x, y = a - b, c - d
    # Sum the original terms to preserve the sign when large offsets cancel.
    m = fsum((a, -b, c, -d)) / 2
    binary = (_softplus(-x) + _softplus(-y)) / 2
    centered = _softplus(-m)
    # Jensen gap = log(1 + (sinh(q/2) / cosh(m/2))**2) / 2.
    # Computing it directly avoids cancellation for almost balanced pairs.
    q = abs(fsum((a, -b, -c, d))) / 2
    gap = 0.0
    if q:
        # q - |m| can lose the smaller of two very different margins.
        diff = min(abs(x), abs(y)) * (1 if (x < 0) != (y < 0) else -1)
        log_ratio = diff + 2 * (log(-expm1(-q)) - log1p(exp(-abs(m))))
        gap = _softplus(log_ratio) / 2
    return m, binary, centered, gap, 1.0 if m > 0 else 0.0 if m < 0 else 0.5


def measure(table):
    """Grade one 4×4 matrix in prompt and correct-digit order 00, 01, 10, 11.

    assignment_nll is joint identity NLL in nats given a bijection, without
    division by four. assignment_credit divides a tied win among all maxima.
    Each x_ or y_ field averages its two edges. margin is the mean correct
    log odds, binary_nll averages the two binary losses, centered_nll uses
    the mean margin, gap is their Jensen difference, and credit grades the
    matching with half credit at zero. Credits are fractions from 0 to 1.

    The caller verifies distinct digit identities and original probabilities.
    Shifted logits are accepted. Row shifts leave all statistics invariant.
    Column shifts can change binary_nll and gap. Ties use stored values exactly.
    """

    def four(v):
        return type(v) in (tuple, list) and len(v) == 4

    if not four(table) or not all(
        four(row) and all(type(v) in (int, float) and -_MAX <= v <= _MAX for v in row)
        for row in table
    ):
        raise ValueError("expected four rows of four finite FP32-range scores")
    t = [tuple(map(float, row)) for row in table]
    relative = [
        fsum(term for i, j in enumerate(order) for term in (t[i][j], -t[i][i]))
        for order in permutations(range(4))
    ]
    peak = max(relative)  # includes the identity, exactly zero
    credit = 1.0 / relative.count(peak) if peak == 0 else 0.0
    relative.remove(peak)
    nll = peak + log1p(fsum(exp(v - peak) for v in relative))
    result = dict(assignment_nll=nll, assignment_credit=credit)
    keys = ("margin", "binary_nll", "centered_nll", "gap", "credit")
    for axis, edges in _EDGES.items():
        rows = [_edge(t, *pair) for pair in edges]
        for name, values in zip(keys, zip(*rows, strict=True), strict=True):
            result[f"{axis}_{name}"] = fsum(values) / 2
    return result
