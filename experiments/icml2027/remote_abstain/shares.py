"""Construct three same-prior distributions without access to a target or its native NLL."""

from collections import Counter
from math import exp, fsum, log
from typing import NamedTuple

import numpy as np

from backoff_state import token
from calibrated_cache import Distribution, FRACTIONS
from short_report_262 import require

from . import TOL


class Vote(NamedTuple):
    channel: int  # Occupied short key length 1/2/3 or exact gate 4.
    position: int
    word: int
    replacement: int
    mass: float  # Includes the active gate's calibrated copy fraction.
    remote: bool


class Forecast(NamedTuple):
    intact: Distribution
    abstain: Distribution
    rotate: Distribution
    votes: tuple
    fraction: float
    conservation: float
    ledger: float


def _lists(row, group):
    if row:
        longest = max(length for _, _, length in row)
        return [(4, [(p, y) for p, y, length in row if length == longest])]
    return [(k, part) for k, part in enumerate(group, 1) if part]


def _rate(intact):
    if intact.gate is None:
        return 0.0
    state = intact.prior
    probabilities = list(map(exp, state.exact if intact.gate == 0 else state.short))
    return fsum(m * f for m, f in zip(probabilities, FRACTIONS, strict=True)) / fsum(probabilities)


def _ledger(lists, opening, rate):
    """Allocate individual shares backwards from the last occupied list."""
    left = rate
    cut = len(opening)
    votes = []
    for i in range(len(lists) - 1, -1, -1):
        channel, part = lists[i]
        n, d = len(part), len({y for _, y in part}) if i else 0
        mass = left / (n + d)
        for p, word in part:
            remote = p < cut
            replacement = word
            if remote:
                require(0 <= p and int(opening[p]) == word, "incorrect archived value")
                replacement = token(int(opening[(p + cut // 2) % cut]))
            votes.append(Vote(channel, p, word, replacement, mass, remote))
        left *= d / (n + d)
    return tuple(votes)


def _fold(lists, opening, rate, base, action):
    """Independent forward computation with the original count denominators.

    An abstaining list still has all its original rows for interpolation.
    Even an empty retained histogram must attenuate preceding votes.
    """
    pooled = {}
    cut = len(opening)
    for i, (_, part) in enumerate(lists):
        n = len(part)
        d = len({y for _, y in part})
        share = n / (n + d) if i else 1.0
        pooled = {word: (1.0 - share) * a for word, a in pooled.items()}
        values = Counter()
        for p, word in part:
            if p < cut:
                if action == "abstain":
                    continue
                if action == "rotate":
                    word = int(opening[p - cut // 2 if p >= cut // 2 else p + cut // 2])
            values[word] += 1
        for word, n_word in sorted(values.items()):
            pooled[word] = pooled.get(word, 0.0) + share * (n_word / n)
    return Distribution(base, tuple((w, rate * weight) for w, weight in sorted(pooled.items())))


def _terms(votes, action):
    """Coalesce only after retaining, rotating or redirecting each occurrence."""
    weights = {}
    for vote in votes:
        if vote.remote and action == "abstain":
            continue
        word = vote.replacement if action == "rotate" else vote.word
        weights.setdefault(word, []).append(vote.mass)
    return {w: fsum(values) for w, values in weights.items()}


def predict(intact, opening, row, group, position):
    """Take the immutable intact forecast from a checked parent step."""
    require(0 < len(opening) <= position and len(opening) % 2 == 0, "unclosed opening")
    require(intact.prior.predict(row, group, position) == intact, "wrong intact forecast")
    lists = _lists(row, group)
    rate = _rate(intact)
    votes = _ledger(lists, opening, rate)
    n_remote = sum(v.remote for v in votes)
    r = fsum(v.mass for v in votes if v.remote)
    b = intact.base
    require(
        _fold(lists, opening, rate, b, "intact") == intact.predictive, "intact histogram changed"
    )
    if n_remote:
        # All-remote has exact native coefficient one, even at the rounding boundary.
        returned = 1.0 if n_remote == len(votes) else b + r
        abstain = _fold(lists, opening, rate, returned, "abstain")
        rotate = _fold(lists, opening, rate, b, "rotate")
    else:
        abstain = rotate = intact.predictive

    local = fsum(v.mass for v in votes if not v.remote)
    conservation = max(abs(b + local + r - 1), abs(abstain.base - b - r), abs(local + r - rate))
    ledger = 0.0
    for action, forecast in zip(
        ("intact", "abstain", "rotate"), (intact.predictive, abstain, rotate), strict=True
    ):
        expected = _terms(votes, action)
        atoms = dict(forecast.atoms)
        require(set(atoms) == set(expected), "support mismatch")
        for code, value in expected.items():
            ledger = max(ledger, abs(atoms[code] - value))
        conservation = max(conservation, abs(forecast.base + fsum(atoms.values()) - 1.0))
    require(
        max(conservation, ledger) <= TOL and all(v.mass > 0 for v in votes),
        "occurrence or mass discrepancy",
    )
    if not any(v.word != v.replacement for v in votes):
        require(rotate == intact.predictive, "no-op rotation changed distribution")
    return Forecast(intact.predictive, abstain, rotate, votes, rate, conservation, ledger)


def score(f, y, native):
    """Check each target from individual contributions independently of histogram reduction."""
    word = token(y)
    remote = [v for v in f.votes if v.remote]
    r = fsum(v.mass for v in remote)
    local_hit = fsum(v.mass for v in f.votes if not v.remote and v.word == word)
    hit = fsum(v.mass for v in remote if v.word == word)
    moved = fsum(v.mass for v in remote if v.replacement == word)
    losses = []
    error = 0.0
    for prediction, extra, returned in zip(
        (f.intact, f.abstain, f.rotate),
        (local_hit + hit, local_hit, local_hit + moved),
        (0.0, r, 0.0),
        strict=True,
    ):
        value = prediction.loss(word, native)
        # Log-space independent evaluation, including neural probabilities that underflow.
        neural = log((1.0 - f.fraction) + returned) - native
        direct = -float(np.logaddexp(neural, log(extra))) if extra else -neural
        error = max(error, abs(value - direct))
        losses.append(value)
    identity = abs((exp(-losses[1]) - exp(-losses[0])) - (r * exp(-native) - hit))
    require(
        max(error, identity) <= TOL and (hit or losses[1] <= losses[0] + TOL),
        "probability or remote miss failure",
    )
    if not remote:
        require(losses[0] == losses[1] == losses[2], "ineligible effect")
    return tuple(losses), local_hit, hit, moved, error, identity
