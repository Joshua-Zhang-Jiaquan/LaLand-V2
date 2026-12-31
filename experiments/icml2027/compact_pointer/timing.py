"""Case-free aggregation of private compact_pointer.benchmark receipts.

Durations are pooled across complete reciprocal pairs. Ratios divide full by
compact time. Any undefined draw leaves the corresponding interval undefined.
No input, score, or scientific verdict is inferred from the timing records.
"""

import math
from collections import Counter

import numpy as np

DOMAINS = {"en": 3, "math": 33}
DRAWS, SEED = 10_000, 42
ESTIMATORS = (
    "primary",
    "full_first",
    "compact_first",
    "raw",
    "raw_full_first",
    "raw_compact_first",
)
# Elements in one eight-block history. The copy-key projection has width 64.
SIZES = dict(
    ids=256,
    keys=256 * 64,
    valid=256,
    bias=256 * 32,
    recent=128,
    pointer=256 * 32,
    log_keep=256,
    log_copy=256,
)
EXACT = {"ids", "recent", "valid"}


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _record(value, names):
    _check(type(value) is dict and value.keys() == set(names), "unexpected report fields")


def _fields(view, totals):
    fields, changed = view["fields"], view["changed"]
    _record(fields, SIZES if changed else ())
    passed = True
    for name, row in fields.items():
        target = totals[name]
        _record(row, target)
        n, d = row["elements"], row["different"]
        v, peak = row["violations"], row["max_absolute"]
        _check(
            all(type(x) is int for x in (n, d, v))
            and n == SIZES[name]
            and 0 <= v <= d <= n
            and d - v <= changed * (n // 8)
            and type(peak) is float
            and math.isfinite(peak)
            and peak >= 0
            and (peak > 0) == (d > 0),
            "inconsistent field comparison",
        )
        if name in EXACT:
            _check(
                d == v and peak.is_integer() and peak <= (1 if name == "valid" else 248069),
                "nonexact integer comparison",
            )
        target["elements"] += n
        target["different"] += d
        target["violations"] += v
        target["max_absolute"] = max(target["max_absolute"], peak)
        passed &= v == 0
    return passed


def _twice(ns, changed):
    """Double all times to represent an even-sample median in integer half-nanoseconds."""
    _check(
        type(ns) is list
        and len(ns) == (6 if changed else 0)
        and all(type(t) is int and 0 < t < 2**63 for t in ns),
        "expected six positive integer timings per changed history",
    )
    if not changed:
        return (0,) * len(ESTIMATORS)
    first, second = ns[::2], ns[1::2]
    return (
        sum(sorted(ns)[2:4]),
        2 * sorted(first)[1],
        2 * sorted(second)[1],
        2 * sum(ns),
        2 * sum(first),
        2 * sum(second),
    )


def _aggregate(domains, pairs):
    # Each row represents both recipients and both exchanges. Match the original
    # PCG64 draw order within the actual label groups, independent of adjacency.
    rng = np.random.Generator(np.random.PCG64(SEED))
    weights = np.zeros((DRAWS, len(pairs)), dtype=np.int64)
    for label, n in DOMAINS.items():
        indices = np.flatnonzero(np.asarray(domains) == label)
        drawn = indices[rng.integers(n, size=(DRAWS, n))]
        np.add.at(weights, (np.arange(DRAWS)[:, None], drawn), 1)
    # Preserve integer sums even for an unusually long recorded stall.
    dtype = np.int64 if len(pairs) * max(map(max, pairs)) < 2**63 else object
    values = np.asarray(pairs, dtype=dtype)
    totals = values.sum(axis=0).reshape(-1, 2)
    draws = (weights @ values).reshape(DRAWS, -1, 2)

    def nanoseconds(x):
        t = int(x)
        return t // 2 if t % 2 == 0 else t / 2

    result = {}
    for j, name in enumerate(ESTIMATORS):
        full, compact = map(int, totals[j])
        a, b = draws[:, j].T
        undefined = int(np.count_nonzero(b == 0))
        interval = None
        if not undefined:
            duration_ratio = np.asarray(a / b, dtype=np.float64)
            interval = np.quantile(duration_ratio, (0.025, 0.975), method="linear").tolist()
        result[name] = dict(
            full_ns=nanoseconds(full),
            compact_ns=nanoseconds(compact),
            ratio=full / compact if compact else None,
            ci95=interval,
            undefined_draws=undefined,
        )
    return result


def summarize(domains, reports):
    """Summarize 36 aligned pair reports. Only the caller can reconcile the route archive."""
    _check(
        type(domains) is list
        and type(reports) is list
        and len(domains) == len(reports) == 36
        and all(type(d) is str for d in domains)
        and Counter(domains) == DOMAINS,
        "expected three en and 33 math pairs",
    )
    totals = {k: dict(elements=0, different=0, violations=0, max_absolute=0.0) for k in SIZES}
    counts, pairs = [], []
    for report in reports:
        _record(report, ("passed", "views"))
        views = report["views"]
        _check(
            type(report["passed"]) is bool and type(views) is list and len(views) == 4,
            "expected a Boolean comparison and four histories",
        )
        sums = [0] * (2 * len(ESTIMATORS))
        passed = True
        for view in views:
            _record(view, ("changed", "fields", "full_ns", "compact_ns"))
            changed = view["changed"]
            _check(type(changed) is int and 0 <= changed <= 8, "invalid number of changed blocks")
            counts.append(changed)
            passed &= _fields(view, totals)
            for i, key in enumerate(("full_ns", "compact_ns")):
                for j, elapsed in enumerate(_twice(view[key], changed)):
                    sums[2 * j + i] += elapsed
        _check(passed == report["passed"], "inconsistent address verdict")
        pairs.append(sums)
    return dict(
        pairs=len(pairs),
        domains=dict(DOMAINS),
        histories=len(counts),
        changed_histories=sum(bool(c) for c in counts),
        changed_blocks=sum(counts),
        fields=totals,
        address_passed=all(f["violations"] == 0 for f in totals.values()),
        seed=SEED,
        draws=DRAWS,
        timing=_aggregate(domains, pairs),
    )
