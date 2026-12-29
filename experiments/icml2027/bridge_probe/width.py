"""Audit hashed posting loss on synthetic long prefixes under an 8 MiB state cap."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .fixtures import cases
from .index import PrefixIndex, _hash, _pairs
from .probe import contrast, high_water_kib

WIDTHS = (18, 19, 20)


def diagnose(index, choice, required):
    """Offline cause of a miss. The selector finishes before labels enter."""
    a, b = required
    if set(required) <= set(choice.selected):
        return "recovered"
    if set(required) <= set(choice.proposed):
        return "rerank"
    if a not in choice.direct_candidates:
        return "anchor_absent"
    if a not in choice.direct[: choice.bridge_anchors]:
        return "anchor_suppressed"
    history = index.tokens[: index.size]
    features = np.setdiff1d(
        np.intersect1d(_pairs(history[a]), _pairs(history[b])), _pairs(history[-1])
    )
    if not len(features):
        return "no_shared_feature"
    codes = _hash(features, index.bucket_bits)
    if np.any(index.postings[codes] == b + 1):
        return "probe_limit"
    # Offline check of the counterfactual exact dictionary, excluded from timing.
    # If even one true feature still has a slot, hash aliasing caused eviction.
    later = _pairs(history[b + 1 : -1])
    for k in features:
        if int((later == k).any(1).sum()) < 2:
            return "collision_eviction"
    return "true_repeats"


def measure(seeds, *, length=524288, name="related", repeats=4):
    totals = {str(w): Counter() for w in WIDTHS}
    timings = {str(w): [] for w in WIDTHS}
    storage = {}
    rates = []
    for i, seed in enumerate(seeds):
        row = next(r for r in cases(seed, length) if r.name == name)
        earlier = row.required[1] < row.required[0]
        scores = {}
        for w in WIDTHS[i % 3 :] + WIDTHS[: i % 3]:
            key = str(w)
            data = totals[key]
            index = PrefixIndex(bucket_bits=w).extend(row.prefix)
            store = index.storage
            size = store["posting_bytes"] + store["frequency_bytes"] + store["allocated_raw_bytes"]
            assert size <= 8 * (1 << 20)
            storage[key] = size
            for r in range(repeats):
                before = time.process_time_ns()
                selection = index.select(policy="guarded")
                timings[key].append((time.process_time_ns() - before) / 1e3)
                assert selection.posting_ids <= 62 and selection.frequency_reads <= 30
                if not r:
                    first = selection
                else:
                    assert first == selection
            outcome = diagnose(index, selection, row.required)
            data[outcome] += 1
            scores[key] = int(outcome == "recovered")
            data.update(
                dict(
                    rows=1,
                    reply_earlier=int(earlier),
                    miss_with_earlier_reply=int(earlier and not scores[key]),
                    anchor_nominated=int(row.required[0] in selection.direct_candidates),
                    all_nominated=int(set(row.required) <= set(selection.proposed)),
                    posting_slots=selection.posting_ids,
                    raw_pages=selection.raw_candidate_pages,
                )
            )
            del index
        rates.append(scores)
    return dict(
        positions=length,
        condition=name,
        per_stream_queries=repeats,
        counts=totals,
        allocated_bytes=storage,
        query_us={
            k: dict(median=round(float(np.median(v)), 3), p95=round(float(np.quantile(v, 0.95)), 3))
            for k, v in timings.items()
        },
        paired_vs_18={str(w): contrast(rates, "18", target=str(w)) for w in WIDTHS[1:]},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("use a new output path")
    original = measure((*range(70100, 70116), *range(81100, 81132)))
    fresh = measure(range(90300, 90428))
    attacks = measure(range(90428, 90460), name="overwritten_pairs")
    short = measure(range(90460, 90588), length=16384)
    report = dict(
        platform="CPU NumPy synthetic",
        numpy=np.__version__,
        retrospective=original,
        fresh=fresh,
        overwritten=attacks,
        short=short,
        peak_process_kib=high_water_kib(),
    )
    with args.out.open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    for trial in (original, fresh, attacks, short):
        print(trial["counts"])


if __name__ == "__main__":
    main()
