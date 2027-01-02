"""Collapse the final 62-slot adjustment into three disjoint groups.

The base reader has already produced its prediction. This audit adapter never
changes the input arrays. Only Forecast is passed into the predictive state.
"""

from typing import NamedTuple

import numpy as np


class Forecast(NamedTuple):
    mass: np.ndarray
    peak: np.ndarray
    priority: np.ndarray


class Observation(NamedTuple):
    group: np.ndarray
    correct: np.ndarray
    loss: np.ndarray
    original: np.ndarray


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def collapse(parts, shift, ids, pair):
    """Verify an existing (per-token NLL, top-one hit) pair before any adjustment."""
    slots = parts.mass
    n = len(slots)
    require(n > 0 and slots.shape == shift.shape == parts.peak.shape == (n, 64)
            and parts.ordinal.shape == parts.hit.shape == (n, 64)
            and parts.target.shape == parts.cost.shape == (n,) and ids.shape == (n, 62),
            "incomplete group observations")
    require(np.isfinite(shift).all() and np.all(slots >= 0) and np.all(parts.peak >= 0)
            and np.all((slots[:, 1:-1] == 0) | (ids >= 0))
            and np.all((parts.target >= 0) & (parts.target < 64)),
            "negative mass, absent slot with support or invalid label")

    # Use the base reader's FP64 arithmetic and precedence for exact ties.
    multiplier = np.exp(shift)
    weight = multiplier * slots
    den = weight.sum(1)
    require(np.all(np.isfinite(den) & (den > 0)), "missing normalizer")
    raw = parts.peak * multiplier
    row = np.arange(n)
    listed = raw[:, 1:-1]
    first = 1 + np.where(listed == listed.max(1, keepdims=True),
                         parts.ordinal[:, 1:-1], 2**30).argmin(1)
    col = np.stack([first, np.full(n, 63), np.zeros(n, np.int64)], axis=1)
    peak = raw[row[:, None], col] / den[:, None]
    priority = parts.ordinal[row[:, None], col]
    mass = np.stack([weight[:, 1:-1].sum(1), weight[:, -1], weight[:, 0]], axis=1) / den[:, None]
    require(np.max(abs(mass.sum(1) - 1)) < 1.e-12 and np.all(peak <= mass)
            and np.all((peak == 0) == (mass == 0)), "invalid reduced probability")
    win = np.where(peak == peak.max(1, keepdims=True), priority, 2**30).argmin(1)

    original = parts.target
    group = np.where(original == 0, 2, np.where(original == 63, 1, 0))
    nll = parts.cost + np.log(den) - shift[row, original]
    hit = parts.hit[row[:, None], col]
    require(np.isfinite(nll).all() and np.all(mass[row, group] > 0)
            and np.all(np.exp(-nll) <= peak[row, group] + 1.e-8)
            and not np.any(hit & (np.arange(3) != group[:, None])),
            "incorrect target probability or hit group")
    require(np.array_equal(pair[0], nll) and np.array_equal(pair[1], hit[row, win]),
            "baseline prediction changed")
    return Forecast(mass, peak, priority), Observation(group, hit, nll, win)
