"""Reconstruct both clocks from all six timestamp pairs, retaining setup and release."""

from statistics import median

from reader_cost import ORDERS, balanced
from restart_audit import check, digest

PAIRS = ("DA", "CA", "DB", "DC", "BA")
PARTS = (
    "setup",
    "prefill_only",
    "prefill",
    "first",
    "through_first",
    "next63",
    "decode",
    "release",
    "total",
)
CLOCKS = ("cpu", "wall")


def split(ns):
    check(
        type(ns) is list and len(ns) == 5 and all(type(v) is int and 0 < v < 10**13 for v in ns),
        "invalid request durations",
    )
    setup, pre, first, rest, release = ns
    return dict(
        setup=setup,
        prefill_only=pre,
        prefill=setup + pre,
        first=first,
        through_first=setup + pre + first,
        next63=rest,
        decode=first + rest,
        release=release,
        total=sum(ns),
    )


def intervals(points):
    check(
        type(points) is list
        and len(points) == 6
        and all(
            type(p) is list and len(p) == 2 and all(type(x) is int and x > 0 for x in p) for p in points
        ),
        "invalid CPU/elapsed timestamps",
    )
    return {clock: [b[i] - a[i] for a, b in zip(points, points[1:])] for i, clock in enumerate(CLOCKS)}


def summarize(rows, expected):
    balanced(ORDERS)
    check(type(rows) is list and len(rows) == 5 and set(expected) == set("ABCD"), "partial trial")
    times = {clock: {k: [] for k in "ABCD"} for clock in CLOCKS}
    end = [0, 0]
    for j, (order, group) in enumerate(zip(("ABCD", *ORDERS), rows, strict=True)):
        check([r["path"] for r in group] == list(order), "unbalanced or reordered trial")
        for entry in group:
            k = entry["path"]
            check(
                set(entry) == {"path", "cpu", "wall", "stamps", "result"}
                and digest(entry["result"]) == digest(expected[k]),
                "execution drift",
            )
            stamps = entry["stamps"]
            deltas = intervals(stamps)
            check(all(a < b for a, b in zip(end, stamps[0], strict=True)), "overlapping trials")
            end = stamps[-1]
            for clock, phase in deltas.items():
                parsed = split(entry[clock])
                check(phase == entry[clock], "timestamps disagree with durations")
                if j:
                    times[clock][k].append(parsed)
    return {clock: aggregate(table) for clock, table in times.items()}


def aggregate(times):
    centers = {
        key: {name: median(t[name] for t in rows) for name in PARTS} for key, rows in times.items()
    }
    ratios = {}
    for pair in PAIRS:
        a, b = pair
        ratios[pair] = {}
        for part in PARTS:
            values = [t[part] / u[part] for t, u in zip(times[a], times[b], strict=True)]
            ratios[pair][part] = dict(
                values=values, median=median(values), minimum=min(values), maximum=max(values)
            )
    return dict(median_ns=centers, ratios=ratios)
