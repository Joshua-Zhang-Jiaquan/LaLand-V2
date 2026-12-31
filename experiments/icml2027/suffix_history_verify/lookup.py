"""Prefix-only votes and posting distances. Labels are consumed after lookup."""

from collections import Counter
from fractions import Fraction

import numpy as np

from suffix_verify.causal import History, require

VIEWS = ("4", "16", "65", "donor")
N = 256
MEDIUM = 16384
FULL = 65536


def ballot(state):
    seen = state.seen
    locations = state.positions.get(tuple(seen[-4:]), ())[-4:]
    if not locations:
        return 0, 0, (), ()
    # Narrow the shortlist one ID at a time while some candidate survives.
    size = 4
    kept = locations
    while size < 16:
        longer = [i for i in kept if i > size and seen[i-size-1] == seen[-size-1]]
        if not longer:
            break
        kept = longer
        size += 1
    require(all(size <= i < len(seen) and seen[i-size:i] == seen[-size:] for i in kept),
            "noncausal or misaligned continuation")
    require(tuple(seen[i] for i in kept) == state.predict(), "disagreement on longest match")
    counts = Counter(seen[i] for i in kept)
    weights = {token: Fraction(n, len(kept)) for token, n in counts.items()}
    return len(locations), size, kept, weights


def observe(ids, counts):
    state = History()
    start = len(ids) - N
    for token in ids[:start].tolist():
        state.observe(token)
    active = np.zeros(N, dtype=bool)
    probs = np.zeros(N)
    old = np.zeros(N, dtype=bool)
    strict = np.zeros(N, dtype=bool)
    votes = []
    for j in range(N):
        t = start + j
        require(len(state.seen) == t, "wrong time")
        num, size, kept, weights = ballot(state)
        votes.append(weights)
        target = int(ids[t])
        if num:
            active[j] = True
            probs[j] = float(weights.get(target, 0))
            correct = [i for i in kept if state.seen[i] == target]
            boundary = len(ids) - MEDIUM
            old[j] = any(i < boundary for i in correct)
            strict[j] = any(t - i > MEDIUM for i in correct)
            ages = [t - i for i in kept]
            counts.update(
                candidates=num, four_candidates=int(num == 4), active=1, ties_kept=len(kept),
                correct=int(bool(correct)), multiple_winners=int(len(kept) > 1),
                distinct_successors=len(weights), maximal_matches=int(size == 16),
                matched_tokens=size, age_sum=sum(ages), age_over_4k=sum(t > 4096 for t in ages),
                age_over_16k=sum(t > MEDIUM for t in ages), older_used=int(min(kept) < boundary),
            )
        state.observe(target)
    require(not (strict & ~old).any(), "strict age exceeds crop count")
    return active, probs, old, strict, votes


def exchange(a, b):
    require(a.shape == b.shape == (FULL,), "wrong donor length")
    swapped = a.copy()
    swapped[:-MEDIUM] = b[:-MEDIUM]
    require(np.array_equal(swapped[-MEDIUM:], a[-MEDIUM:]) and not np.array_equal(a, swapped),
            "broken prefix exchange")
    return swapped


def rebuild(ids):
    require(ids.shape == (110, FULL) and ids.dtype.kind in "ui"
            and ids.min() >= 0 and ids.max() < 248070, "invalid histories")
    require(len({x[-N:].tobytes() for x in ids}) == 110, "duplicate targets")
    cache = {k: (np.zeros((110, N), dtype=bool), np.zeros((110, N))) for k in VIEWS}
    counts = {k: Counter() for k in VIEWS}
    correct = np.zeros((110, N), dtype=bool)
    strict = changes = 0
    for i, own in enumerate(ids):
        views = (own[-4096:], own[-MEDIUM:], own, exchange(own, ids[i ^ 1]))
        for key, view in zip(VIEWS, views, strict=True):
            active, probs, old, distant, votes = observe(view, counts[key])
            cache[key][0][i] = active
            cache[key][1][i] = probs
            if key == "16":
                medium = votes
            if key == "65":
                correct[i] = old
                strict += int(distant.sum())
                changes += sum(a != b for a, b in zip(medium, votes, strict=True))
    audit = dict(
        activity={k: dict(v) for k, v in counts.items()},
        changed=changes, strict_age_correct=strict, correct_older=int(correct.sum()),
        history_count=110 * 4, paths=110 * 4 * 4,
    )
    return cache, correct, audit
