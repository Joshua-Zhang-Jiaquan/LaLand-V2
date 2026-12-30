"""Case-free review of the two timing passes with no Torch dependency."""

from itertools import product
from statistics import median
from math import isfinite

ARMS = ("native", "batch", "state", "pages")
REPEATS = 8
ABSENT = ("nonpositive_when_present", "nonzero_when_empty")
COUNTS = ("live_views", "retained_bytes")
TOLERANCE = 3e-5


def cohort():
    return product((64, 256), (8, 64), (False, True), ("uniform", "recent", "repeated"))


def rotation(i):
    j = i % len(ARMS)
    return ARMS[j:] + ARMS[:j]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def valid_number(x):
    return type(x) in (float, int) and isfinite(x) and x >= 0


def read_arm(d, gated):
    timings = d["pairs_ns"]
    require(
        len(timings) == REPEATS
        and all(len(pair) == 2 and all(type(t) is int and t > 0 for t in pair) for pair in timings),
        "missing or invalid timings",
    )
    require(median(sum(pair) for pair in timings) == d["median_ns"], "median mismatch")
    require(all(type(d[k]) is int and d[k] > 0 for k in COUNTS), "invalid storage")
    require(all(type(d[k]) is int and d[k] >= 0 for k in ABSENT), "invalid count")
    errors = [d["state_l2"], *d["gradient_l2"]]
    require(
        len(errors) == (5 if gated else 3) and all(valid_number(x) for x in errors),
        "invalid errors",
    )
    return max(errors) <= TOLERANCE and not any(d[k] for k in ABSENT)


def inspect(report):
    require(
        report["clock"] == "process_time_ns"
        and report["device"] == "cpu"
        and report["synthetic"] is True
        and report["hardware_qualified"] is False
        and report["threads"] == 1
        and report["chunk"] == 16
        and report["tile"] == 32
        and isinstance(report["torch"], str)
        and report["torch"],
        "scope",
    )
    require(report["order"] == [list(rotation(i)) for i in range(REPEATS)], "time order")
    rows = report["cases"]
    require(len(rows) == 24, "missing conditions")
    failures = {m: 0 for m in ARMS}
    for (pages, cut, gated, route), row in zip(cohort(), rows, strict=True):
        require(
            row["pages"] == pages
            and row["cut"] == cut
            and row["gated"] is gated
            and row["route"] == route
            and row["dim"] == 64
            and set(row["arms"]) == set(ARMS),
            "wrong case or missing arm",
        )
        for m, d in row["arms"].items():
            failures[m] += int(not read_arm(d, gated))
            if m == "batch":
                require(
                    d["state_l2"] == 0 and max(d["gradient_l2"]) == 0, "positive reference changed"
                )
    stats = {}
    for m in ARMS:
        by_ref = {}
        selected = [r["arms"][m] for r in rows]
        for ref in ("native", "batch"):
            for key in ("median_ns", "retained_bytes"):
                ratios = [r["arms"][m][key] / r["arms"][ref][key] for r in rows]
                by_ref[key + "_over_" + ref] = dict(
                    median=median(ratios),
                    minimum=min(ratios),
                    maximum=max(ratios),
                    lower=sum(x < 1 for x in ratios),
                )
        stats[m] = dict(
            parity_failures=failures[m],
            worst_state=max(x["state_l2"] for x in selected),
            worst_gradient=max(max(x["gradient_l2"]) for x in selected),
            **by_ref,
        )
    return stats


def compare_pair(a, b):
    left, right = inspect(a), inspect(b)
    require(a["torch"] == b["torch"], "changed software")
    for x, y in zip(a["cases"], b["cases"], strict=True):
        for m in ARMS:
            for k in (*ABSENT, *COUNTS, "state_l2", "gradient_l2"):
                require(x["arms"][m][k] == y["arms"][m][k], "changed numerical or storage record")
    return left, right
