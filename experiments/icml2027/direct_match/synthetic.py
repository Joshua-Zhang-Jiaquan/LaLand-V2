"""Prefix-only falsification of two decisions with a supplied pair and four proposals.

No search or pointer runs here. A wrong acceptance commits to an incorrect reply
or copies an absent key. A veto withholds a proposal and never supplies a new one.
Each family repeats the same generated IDs across interventions.
"""

from collections import Counter
import json
from typing import NamedTuple

import numpy as np
from bridge_probe.conditional import ConditionalIndex
from bridge_probe.index import _hash, _pairs

from .guard import decide

SEED = 20261230
WIDTHS = tuple(range(5, 12)) * 2


class Trial(NamedTuple):
    prefix: np.ndarray
    proposals: np.ndarray
    answer: np.ndarray | None


def _page(filler, entry, start=0):
    """Keep exactly the same filler IDs across shifts."""
    rest = filler[: 16 - len(entry)]
    return np.concatenate((rest[:start], entry, rest[start:]))


def _conditions(symbols, width, collision):
    neutral, pad, companion, outside, background, keys, values, rivals = symbols
    key, value, replacement = keys[:width], values[:4], rivals[:4]
    record = np.r_[key, value]
    source = _page(pad, record)
    visible = _page(background, key)
    stale = _page(outside, np.r_[key, replacement])

    def trial(
        first=source,
        second=companion,
        query=visible,
        before=neutral,
        after=outside,
        proposals=value,
        answer=value,
    ):
        return Trial(np.stack((before, first, second, after, query)), proposals, answer)

    def repeated(pattern):
        repeated_key = keys[pattern]
        return trial(
            first=_page(pad, np.r_[repeated_key, value]), query=_page(background, repeated_key)
        )

    missing, wrong = value.copy(), value.copy()
    missing[width % 4] = -1
    wrong[width % 4] = replacement[0]
    # A seven-ID prefix of an absent eight-ID key gives a plausible but wrong continuation.
    partial = _page(pad, np.r_[keys[:7], rivals[4], replacement])
    return {
        "unrelated": trial(),
        "source_shift": trial(first=_page(pad, record, 12 - width)),
        "query_shift": trial(query=_page(background, key, 16 - width)),
        "second_slot": trial(first=companion, second=source),
        "repeated_four_pairs": repeated([0, 1, 2, 3, 0, 1, 2, 3]),
        "repeated_three_pairs": repeated([0, 1, 2, 0, 1, 2, 0, 1]),
        "tie_without_room": trial(second=_page(companion, key, 16 - width)),
        "stronger_without_room": trial(second=_page(companion, visible[: width + 1], 15 - width)),
        "partial_record": trial(first=_page(pad, record[:-2], 14 - width), answer=None),
        "missing_proposal": trial(proposals=missing),
        "wrong_proposal": trial(proposals=wrong),
        "absent_near_key": trial(
            first=partial, query=_page(background, keys[:8]), proposals=partial[7:11], answer=None
        ),
        # Only the order of two outside pages differs between these replacement trials.
        "newer_replacement": trial(after=stale, answer=replacement),
        "older_replacement": trial(before=stale, after=neutral),
        "agreeing_duplicate": trial(after=_page(outside, record)),
        "near_rival": trial(after=_page(outside, np.r_[key[:-1], rivals[4], replacement])),
        "hash_collision": trial(after=_page(outside, collision)),
    }


def _family(seed, width):
    """Choose a clean alphabet with exactly one deliberate bucket collision.

    Filter only on prefix bucket identities, before making any decisions.
    The relabeling preserves every equality and uses a disjoint alphabet.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(32):
        ids = rng.choice(248070, 256 + 8192, replace=False).astype(np.int64)
        candidates = ids[256:].reshape(-1, 2)
        buckets = _hash(_pairs(candidates).ravel(), 20)
        order = np.argsort(buckets, kind="stable")
        twins = np.flatnonzero(np.diff(buckets[order]) == 0)
        if not len(twins):
            continue
        i = int(twins[0])
        origin, collision = candidates[order[i : i + 2]]
        symbols = ids[:128].reshape(8, 16)
        symbols[5, :2] = origin
        rows = _conditions(symbols, width, collision)
        raw = rows["unrelated"].prefix
        renamed = ids[128:256][np.unique(raw, return_inverse=True)[1].reshape(raw.shape)]
        answer = renamed[1, width : width + 4]
        rows["relabeled"] = Trial(renamed, answer, answer)
        pairs = np.unique(_pairs(np.stack([r.prefix for r in rows.values()])))
        if len(np.unique(_hash(pairs, 20))) == len(pairs) - 1:
            return rows
    raise RuntimeError("could not isolate the deliberate bucket collision")


def _observe(row):
    # The index deliberately excludes the final visible page from all page counts.
    index = ConditionalIndex().extend(row.prefix.ravel())
    match = decide(row.prefix[-1], row.prefix[1:3], row.proposals, index.frequency)
    right = row.answer is not None and np.array_equal(row.proposals, row.answer)
    veto = match.local and not match.singleton
    return dict(
        queries=1,
        correct_proposals=int(right),
        local_accepted=int(match.local),
        singleton_accepted=int(match.singleton),
        local_correct=int(match.local and right),
        local_wrong=int(match.local and not right),
        singleton_correct=int(match.singleton and right),
        singleton_wrong=int(match.singleton and not right),
        vetoed_correct=int(veto and right),
        vetoed_wrong=int(veto and not right),
        frequency_probes=match.probes,
    )


def report():
    conditions, total = {}, Counter()
    peak = 0
    for i, width in enumerate(WIDTHS):
        for name, row in _family(SEED + i, width).items():
            counts = _observe(row)
            conditions.setdefault(name, Counter()).update(counts)
            total.update(counts)
            peak = max(peak, counts["frequency_probes"])
    return dict(
        version="direct-match-synthetic-v1",
        seed=SEED,
        families=len(WIDTHS),
        conditions=conditions,
        total=total,
        work=dict(
            supplied_pairs=total["queries"],
            guard_calls=total["queries"],
            historical_pages_indexed=4 * total["queries"],
            frequency_probes=total["frequency_probes"],
            max_probes_per_query=peak,
            pointer_evaluations=0,
            retrieval_calls=0,
        ),
    )


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, separators=(",", ":"), allow_nan=False))
