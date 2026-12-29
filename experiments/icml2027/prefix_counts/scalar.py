"""Scalar checks on one committed prefix and one output slot. No persistent state."""

import math

_PAGE = 16
_VOCAB = 248070


def outside(prefix, positions, requested):
    """Count requested IDs by visiting only external positions, with -1 denoting absence."""
    if type(prefix) is not list or not 32 <= len(prefix) <= 524288 or len(prefix) % 32:
        raise ValueError("expected a nonempty clean block prefix")
    query = len(prefix) // _PAGE - 1
    if (
        type(positions) is not list
        or len(positions) != 2
        or any(type(p) is not int for p in positions)
        or not 0 <= positions[0] < query
        or not -1 <= positions[1] < query
        or positions[0] == positions[1]
    ):
        raise ValueError("expected distinct raw historical pages and an optional missing second")
    if type(requested) not in (list, tuple) or any(
        type(x) is not int or not -1 <= x < _VOCAB for x in requested
    ):
        raise ValueError("invalid requested IDs")

    excluded = {query, *positions}
    counts = {x: 0 for x in requested if x >= 0}
    total = 0
    for i, x in enumerate(prefix):
        if type(x) is not int or not 0 <= x < _VOCAB:
            raise ValueError("invalid prefix ID")
        if i // _PAGE not in excluded:
            total += 1
            if x in counts:
                counts[x] += 1
    return [counts.get(x, 0) for x in requested], total


def tilt(weights, counts, theta):
    """Reweight 32 raw addresses in FP64, preserving each 16-address page's mass."""
    if type(theta) not in (int, float) or theta not in (0, -0.5, 0.5, -1, 1):
        raise ValueError("unexpected count exponent")
    if (
        type(weights) is not list
        or len(weights) != 32
        or any(type(w) is not float or not math.isfinite(w) or w < 0 for w in weights)
    ):
        raise ValueError("expected 32 finite nonnegative FP64 weights")
    if (
        type(counts) is not list
        or len(counts) != 32
        or any(type(c) is not int or c < 0 for c in counts)
    ):
        raise ValueError("expected 32 nonnegative integer counts")

    out = weights.copy()
    if theta == 0:
        return out
    for start in (0, _PAGE):
        lanes = [j for j in range(start, start + _PAGE) if weights[j] > 0]
        if len({counts[j] for j in lanes}) <= 1:
            continue
        # Factor out the largest weight before taking the ratio. This also works
        # when all active weights on a page are extremely small.
        peak = max(weights[j] for j in lanes)
        mass = math.fsum(weights[j] for j in lanes)
        scaled = [(weights[j] / peak) * (1 + counts[j]) ** theta for j in lanes]
        norm = math.fsum(scaled)
        for j, z in zip(lanes, scaled, strict=True):
            out[j] = mass * (z / norm)
    return out
