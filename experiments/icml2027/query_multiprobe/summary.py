"""Grade completed reads and retain counts only."""

from query_coverage.grade import _paired
from query_replay.binding import LANGUAGES, require
from .online import DEPTH


READS = ("first", "common", "next", "edited")
ROUTES = (*DEPTH, "full")
FIELDS = {"candidates": 64, "shortlist": 16, "selected": 2}
COMPARISONS = (("first", "next"), ("first", "common"), ("common", "next"), ("next", "edited"))


def event(bounded, reference, position):
    """Consume an evidence coordinate only after both search procedures have returned."""
    n = len(reference["first"].exhaustive)
    require(
        type(position) is int
        and 0 <= position < n * 16
        and position % 128 == 0
        and set(bounded) == set(reference) == set(READS),
        "Invalid coverage event",
    )
    target = position // 16
    events = {}
    for point in READS:
        plans = bounded[point]
        ref = reference[point]
        require(
            set(plans) == DEPTH.keys()
            and plans["exact"].posted == ref.posted
            and plans["exact"].ranked == ref.ranked
            and len(ref.exhaustive) == n + 2 * int(point in ("next", "edited")),
            "Bounded exact and independent legal ranks disagree",
        )
        for policy, result in plans.items():
            used = result.probes - result.empty
            require(
                result.probes * DEPTH[policy] == 64
                and 0 <= used <= result.probes
                and max(used, len(result.posted)) <= result.entries <= used * DEPTH[policy],
                "Inconsistent read counters",
            )
            ids = set(result.ranked)
            require(
                len(ids) == max(len(result.posted), min(2, len(ref.exhaustive))) <= 64
                and result.posted <= ids
                and tuple(i for i in ref.exhaustive if i in ids) == result.ranked,
                "Illegal, repeated or incorrectly ranked candidate",
            )
        ranks = {k: v.ranked for k, v in plans.items()}
        ranks["full"] = ref.exhaustive
        sets = {
            name: {field: set(rank[:limit]) for field, limit in FIELDS.items()}
            for name, rank in ranks.items()
        }
        events[point] = dict(
            work={k: v.work() for k, v in plans.items()},
            sizes={k: {f: len(ids) for f, ids in v.items()} for k, v in sets.items()},
            hits={k: {f: target in ids for f, ids in v.items()} for k, v in sets.items()},
            shared={
                name: {
                    base: {f: len(sets[base][f] & sets[name][f]) for f in FIELDS}
                    for base in ("exact", "full")
                    if name != base
                }
                for name in DEPTH
            },
        )
    return events


def _sums(values):
    return {k: sum(v[k] for v in values) for k in values[0]}


def _comparison(rows, reference, policy):
    overlap = [r["shared"][policy][reference] for r in rows]
    return dict(
        shared_ids=_sums(overlap),
        selected_shared_histogram={
            str(k): sum(x["selected"] == k for x in overlap) for k in range(3)
        },
        evidence={
            f: _paired((r["hits"][reference][f], r["hits"][policy][f]) for r in rows)
            for f in FIELDS
        },
    )


def _group(events):
    reads = {}
    for point in READS:
        rows = [e[point] for e in events]
        metrics = {}
        for name in ROUTES:
            cell = dict(
                slots=_sums([r["sizes"][name] for r in rows]),
                hits=_sums([r["hits"][name] for r in rows]),
            )
            if name != "full":
                work = [r["work"][name] for r in rows]
                cell.update(
                    work_totals=_sums(work),
                    max_posting_entries=max(x["posting_entries"] for x in work),
                    max_candidates=max(x["scored_candidates"] for x in work),
                    vs_full=_comparison(rows, "full", name),
                )
                if name != "exact":
                    cell["vs_exact"] = _comparison(rows, "exact", name)
            metrics[name] = cell
        reads[point] = metrics

    changes = {}
    for left, right in COMPARISONS:
        changes[left + "_to_" + right] = {
            name: {
                f: _paired((e[left]["hits"][name][f], e[right]["hits"][name][f]) for e in events)
                for f in FIELDS
            }
            for name in ROUTES
        }
    return dict(queries=len(events), reads=reads, changes=changes)


def summarize(events):
    require(
        set(events) == set(LANGUAGES) and all(len(events[k]) == 20 for k in LANGUAGES),
        "Incomplete development panel",
    )
    return dict(
        domains={k: _group(events[k]) for k in LANGUAGES},
        overall=_group([e for k in LANGUAGES for e in events[k]]),
    )
