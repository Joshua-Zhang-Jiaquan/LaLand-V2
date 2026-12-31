"""Paired request costs with no approximation between the integer clock boundaries."""

from statistics import median

from reader_cost import ORDERS, balanced
from restart_audit import check

PAIRS = ("AD", "AB", "CD", "AC", "BD")
PARTS = ("setup", "prefill", "through_first", "decode", "release", "total")
CLOCKS = ("cpu", "wall")


def split(ns):
    """Setup, remaining prefill, first decision, next 63 and synchronous cleanup."""
    check(type(ns) is list and len(ns) == 5 and
          all(type(v) is int and 0 < v < 10**13 for v in ns), "invalid durations")
    setup, pre, first, rest, release = ns
    return dict(setup=setup, prefill=setup + pre, through_first=setup + pre + first,
                decode=first + rest, release=release, total=sum(ns))


def aggregate(trials):
    times = {k: {name: median(t[k][name] for t in trials) for name in PARTS}
             for k in "ABCD"}
    pairs = {}
    for pair in PAIRS:
        a, b = pair
        ratios = {}
        for name in PARTS:
            values = [t[a][name] / t[b][name] for t in trials]
            ratios[name] = dict(values=values, median=median(values),
                                minimum=min(values), maximum=max(values))
        pairs[pair] = ratios
    return dict(median_ns=times, ratios=pairs)


def summarize(trials, reference):
    balanced(ORDERS)
    check(len(trials) == 5 and set(reference) == {"C", "D"}, "missing decoder reference")
    data = {k: [] for k in CLOCKS}
    for i, (order, block) in enumerate(zip(("ABCD", *ORDERS), trials, strict=True)):
        check([entry["path"] for entry in block] == list(order), "wrong trial order")
        for entry in block:
            k = entry["path"]
            check(set(entry) == {"path", "cpu", "wall", "observed"}
                  and entry["observed"] == reference["D" if k in "BD" else "C"],
                  "changed decisions or work")
        for clock in CLOCKS:
            u = {row["path"]: split(row[clock]) for row in block}
            if i:
                data[clock].append(u)
    return {clock: aggregate(v) for clock, v in data.items()}
