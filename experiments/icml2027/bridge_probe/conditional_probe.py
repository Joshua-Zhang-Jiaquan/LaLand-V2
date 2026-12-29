"""Synthetic-only control panel for lexical rank protection and bounded dual search."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .conditional import ConditionalIndex, METHODS
from .fixtures import Case, cases
from .guarded import extended
from .probe import contrast, high_water_kib


def competing(seed):
    """Two independent phrases and competing chains, with no task marker."""
    rng = np.random.default_rng(seed + 900000)
    raw = rng.integers(0, 8192, size=(1024, 16), dtype=np.int32)
    chosen = rng.random(raw.shape) < 0.24
    raw[chosen] = rng.integers(64, size=chosen.sum())
    a, b, c, d = map(int, rng.choice(1000, 4, replace=False))
    key = int(rng.integers(4, 9))
    phrase = int(rng.integers(4, 17 - key))
    alias = int(rng.integers(4, 9))
    pool = rng.choice(8192, size=64, replace=False)
    x, p, y, z, v, w, t = np.split(pool, np.cumsum([key, phrase, alias, min(8, 16 - phrase), 4, 4]))

    def place(arr, loc, items):
        start = int(rng.integers(17 - len(items)))
        arr[loc, start : start + len(items)] = items

    place(raw, c, np.r_[p, z])
    place(raw, d, np.r_[z, t[:4]])
    for kind in ("span", "chain", "same_key"):
        data = raw.copy()
        place(data, a, np.r_[x, y if kind == "chain" else v])
        if kind != "span":
            place(data, b, np.r_[y if kind == "chain" else x, w])
        required = {"span": (a,), "chain": (a, b), "same_key": (min(a, b), max(a, b))}[kind]
        for order, words in (("last", np.r_[p, x]), ("first", np.r_[x, p])):
            arr = data.copy()
            arr[-1, -len(words) :] = words
            yield Case(kind + "_with_decoy_" + order, arr.ravel(), required)


def outcome(row):
    idx = ConditionalIndex().extend(row.prefix)
    choice = idx.compare_routes()
    needed = set(row.required)
    values = Counter(rows=1)
    for method in METHODS:
        pair = getattr(choice, method)
        values[method] = int(needed <= set(pair))
        values[method + "_last_role_first"] = int(pair[0] == row.required[-1])
        values[method + "_changed_first"] = int(pair[0] != choice.lexical[0])
    values["either_pair"] = max(values["lexical"], values["bridge"])
    values["either_pair_keeping_first"] = max(
        values["lexical"], values["bridge"] * int(choice.lexical[0] in choice.bridge)
    )
    assert not values["protected_changed_first"]
    assert values["protected"] <= values["either_pair_keeping_first"] <= values["either_pair"]
    assert choice.posting_slots <= 124 and choice.count_reads <= 30 and choice.staged_pages <= 128
    return values


def experiment(streams=128):
    results = defaultdict(list)
    for i in range(streams):
        for generator in (extended, competing):
            for row in generator(102300 + i):
                results[row.name].append(outcome(row))
    summary = {}
    for name, rows in results.items():
        total = Counter()
        for row in rows:
            total.update(row)
        summary[name] = dict(
            counts=total,
            paired_vs_lexical={k: contrast(rows, "lexical", target=k) for k in METHODS[1:]},
        )
    return dict(positions=16384, seed_start=102300, streams=streams, conditions=summary)


def scaling(streams=16, repeats=8):
    profile = []
    ConditionalIndex().extend(next(cases(98789)).prefix).compare_routes()
    for n in (16384, 65536, 131072, 262144, 524288):
        timings = defaultdict(list)
        build = []
        counts = Counter()
        for i in range(streams):
            row = next(cases(103000 + i, n))
            tick = time.process_time_ns()
            idx = ConditionalIndex().extend(row.prefix)
            build.append((time.process_time_ns() - tick) / 1e6)
            for j in range(repeats):
                order = ("dual", "bridge") if (i + j) % 2 else ("bridge", "dual")
                for key in order:
                    tick = time.process_time_ns()
                    if key == "dual":
                        result = idx.compare_routes()
                    else:
                        comparator = idx.select(policy="guarded")
                    timings[key].append((time.process_time_ns() - tick) / 1e3)
                assert result.bridge == comparator.selected
                if j == 0:
                    first = result
                else:
                    assert result == first
            counts.update({k: int(set(row.required) <= set(getattr(result, k))) for k in METHODS})
            counts.update(
                dict(
                    posting_slots=result.posting_slots,
                    count_reads=result.count_reads,
                    staged_pages=result.staged_pages,
                )
            )
        profile.append(
            dict(
                positions=n,
                counts=counts,
                storage=idx.storage,
                build_median_ms=round(float(np.median(build)), 3),
                timing={
                    k: dict(
                        median_us=round(float(np.median(v)), 3),
                        p95_us=round(float(np.quantile(v, 0.95)), 3),
                    )
                    for k, v in timings.items()
                },
            )
        )
    return dict(streams=streams, repeats=repeats, seed_start=103000, profile=profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("use a new output path")
    report = dict(
        platform="CPU NumPy synthetic",
        numpy=np.__version__,
        paired=experiment(),
        scaling=scaling(),
        peak_process_kib=high_water_kib(),
    )
    with args.out.open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    for name, r in report["paired"]["conditions"].items():
        print(
            name, [r["counts"][k] for k in (*METHODS, "either_pair_keeping_first", "either_pair")]
        )
    for row in report["scaling"]["profile"]:
        print(row["positions"], row["timing"])


if __name__ == "__main__":
    main()
