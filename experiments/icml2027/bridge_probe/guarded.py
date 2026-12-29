"""Fresh synthetic bridge ablations. All controls use the identical observable prefix."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .control import lexical
from .fixtures import Case, cases
from .index import PrefixIndex
from .probe import contrast, high_water_kib

POLICIES = ("score", "protect", "trigram", "guarded")
METHODS = ("lexical62", "direct30", *POLICIES)


def clean_competitor(rows, seed):
    """Change only the page sharing a value with a two-direct record."""
    src = rows["two_direct"]
    altered = src.prefix.copy().reshape(-1, 16)
    p = rows["changed"].required[1]
    assert p not in src.required
    altered[p] = np.random.default_rng(seed + 1313).integers(8192, size=16)
    return Case("two_direct_clean", altered.ravel(), src.required)


def extended(seed):
    rows = {r.name: r for r in cases(seed)}
    yield from rows.values()
    yield clean_competitor(rows, seed)
    small = next(cases(seed, vocabulary=128))
    yield small._replace(name="small_vocab")

    source, alternate = rows["related"], rows["changed"]
    a, b = source.required
    c, _ = alternate.required
    # The generator draws disjoint key alphabets. Isolate the changed span
    # here to synthesize new questions. Only the resulting raw prefix is read.
    diff = np.flatnonzero(source.prefix != alternate.prefix)
    x, u = source.prefix[diff], alternate.prefix[diff]
    assert 4 <= len(x) <= 8 and diff.min() >= len(source.prefix) - 16
    query = source.prefix.copy()
    query[-2 * len(x) : -len(x)] = u
    # These are the SAME observed query with two incompatible required pairs.
    yield Case("joint_direct", query, (a, c))
    yield Case("joint_chain", query, (a, b))

    # A legitimate bridge supported by a shared bigram alone.
    rng = np.random.default_rng(seed + 34441)
    weak = source.prefix.copy().reshape(-1, 16)
    weak[[a, b]] = rng.integers(8192, size=(2, 16))
    y = rng.integers(8192, size=2)
    start = int(rng.integers(15 - len(x)))
    weak[a, start : start + len(x) + 2] = np.concatenate((x, y))
    start = int(rng.integers(11))
    weak[b, start : start + 2] = y
    yield Case("short_link", weak.ravel(), (a, b))


def retrospective():
    totals = Counter()
    for seed in range(40400, 40528):
        rows = {r.name: r for r in cases(seed)}
        original = rows["two_direct"]
        chosen = PrefixIndex().extend(original.prefix).select().selected
        clean = PrefixIndex().extend(clean_competitor(rows, seed).prefix).select().selected
        missed = set(chosen) != set(original.required)
        totals.update(
            dict(
                rows=1,
                missed=int(missed),
                competitor_in_miss=int(missed and rows["changed"].required[1] in chosen),
                recovered_after_removal=int(missed and set(clean) == set(original.required)),
                lost_after_removal=int(not missed and set(clean) != set(original.required)),
            )
        )
    return totals


def trial(case):
    prefix = case.prefix
    index = PrefixIndex().extend(prefix)
    direct = index.select(bridge=False)
    choices = {policy: index.select(policy=policy) for policy in POLICIES}
    pairs = {"direct30": direct.selected, "lexical62": lexical(prefix)}
    pairs.update({k: r.selected for k, r in choices.items()})
    required = set(case.required)
    stats = Counter(rows=1)
    for k, pair in pairs.items():
        assert len(set(pair)) == 2 and min(pair) >= 0 and max(pair) < len(prefix) // 16 - 1
        stats[k] = int(required <= set(pair))
        stats[k + "_first"] = int(pair[0] == case.required[-1])
    for k, r in choices.items():
        assert r.direct == direct.selected
        assert r.raw_candidate_pages <= r.posting_ids <= 62 and r.frequency_reads <= 30
        stats[k + "_all_nominated"] = int(required <= set(r.proposed))
        stats[k + "_changed_set"] = int(set(r.selected) != set(r.direct))
    return stats


def paired(count=128):
    records = defaultdict(list)
    for i in range(count):
        for case in extended(51000 + i):
            records[case.name].append(trial(case))
    summary = {}
    for name, rows in records.items():
        totals = Counter()
        for row in rows:
            totals.update(row)
        summary[name] = dict(
            counts=totals,
            guarded_minus={k: contrast(rows, k, target="guarded") for k in METHODS[:-1]},
        )
    joint = {}
    for left, right in (
        ("related", "changed"),
        ("related", "moved"),
        ("near", "near_changed"),
        ("joint_direct", "joint_chain"),
        ("two_direct", "two_direct_clean"),
    ):
        joint[left + "_and_" + right] = {
            k: sum(a[k] * b[k] for a, b in zip(records[left], records[right], strict=True))
            for k in METHODS
        }
    assert all(v == 0 for v in joint["joint_direct_and_joint_chain"].values())
    return dict(seed_start=51000, streams=count, positions=16384, conditions=summary, paired=joint)


def scaling(count=32, repeats=8):
    profile = []
    PrefixIndex().extend(next(cases(81201)).prefix).select(policy="guarded")
    for n in (16384, 65536, 131072, 262144, 524288):
        timings = {"score": [], "guarded": []}
        totals = Counter()
        for i in range(count):
            row = next(cases(81100 + i, n))
            idx = PrefixIndex().extend(row.prefix)
            for r in range(repeats):
                # Alternate order on a shared index to spread cache effects.
                for key in ("score", "guarded") if (r + i) % 2 else ("guarded", "score"):
                    start = time.process_time_ns()
                    res = idx.select(policy=key)
                    timings[key].append((time.process_time_ns() - start) / 1e3)
                    assert res.posting_ids <= 62 and res.frequency_reads <= 30
                    if not r:
                        totals[key + "_all"] += int(set(row.required) <= set(res.selected))
                        totals[key + "_nominated"] += int(set(row.required) <= set(res.proposed))
                        totals[key + "_anchor_nominated"] += int(
                            row.required[0] in res.direct_candidates
                        )
                        totals[key + "_posting_ids"] += res.posting_ids
                        totals[key + "_staged"] += res.raw_candidate_pages
        profile.append(
            dict(
                positions=n,
                streams=count,
                per_stream_queries=repeats,
                totals=totals,
                timings={
                    k: dict(
                        median_us=round(float(np.median(t)), 3),
                        p95_us=round(float(np.quantile(t, 0.95)), 3),
                    )
                    for k, t in timings.items()
                },
            )
        )
    return dict(seed_start=81100, profile=profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("use a new output path")
    report = dict(
        platform="CPU NumPy synthetic",
        numpy=np.__version__,
        retrospective=retrospective(),
        paired=paired(),
        timing=scaling(),
        peak_process_kib=high_water_kib(),
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(report["retrospective"])
    for name, record in report["paired"]["conditions"].items():
        print(name, [record["counts"][k] for k in METHODS])
    for row in report["timing"]["profile"]:
        print(row["positions"], row["totals"])


if __name__ == "__main__":
    main()
