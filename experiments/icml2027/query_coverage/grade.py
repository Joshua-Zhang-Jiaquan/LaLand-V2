"""Grade only completed searches. Discard page identities immediately after grading."""

from query_replay import replay
from query_replay.binding import FIELDS, LANGUAGES, require

BANDS = ("1-2", "3-16", "17-64", "65+")
STAGES = ("projection_miss", "posting_cap", "shortlist_cut", "top_two_cut", "selected")
FULL = ("full_top2", "full_top16", "full_top64")
METRICS = ("collision", "posted", "fallback", "candidates", "shortlist", "selected", *FULL)


def _full(order, page):
    return {k: page in order[:limit] for k, limit in zip(FULL, (2, 16, 64), strict=True)}


def _hits(result, page):
    candidate = page in result.ranked
    return dict(
        collision=page in result.collisions,
        posted=page in result.posted,
        fallback=candidate and page not in result.posted,
        candidates=candidate,
        shortlist=page in result.ranked[:16],
        selected=page in result.ranked[:2],
        **_full(result.exhaustive, page),
    )


def event(routes, position):
    """The position first enters here, after intact and unrelated-key searches have finished."""
    a, b, c = routes
    n = len(a.exhaustive)
    require(
        type(position) is int
        and 0 <= position < n * 16
        and position % 128 == 0
        and len(b.exhaustive) == len(c.exhaustive) == n + 2,
        "Invalid development binding",
    )
    page = position // 16
    # Filtering by the first legal pool preserves the same deterministic tie breaker.
    common = tuple(i for i in b.exhaustive if i < n)
    return dict(
        first=_hits(a, page),
        next=_hits(b, page),
        edited=_hits(c, page),
        common=_full(common, page),
        reference=replay._event(tuple(r.native() for r in routes), position),
    )


def _paired(pairs):
    groups = [[0, 0], [0, 0]]
    for before, after in pairs:
        groups[before][after] += 1
    (neither, gains), (losses, both) = groups
    return dict(
        before=losses + both,
        after=gains + both,
        both=both,
        neither=neither,
        gains=gains,
        losses=losses,
    )


def _cross(hits):
    cells = {stage: {band: 0 for band in BANDS} for stage in STAGES}
    for r in hits:
        if not r["candidates"]:
            stage = "posting_cap" if r["collision"] else "projection_miss"
        elif not r["shortlist"]:
            stage = "shortlist_cut"
        elif not r["selected"]:
            stage = "top_two_cut"
        else:
            stage = "selected"
        band = BANDS[next((j for j, k in enumerate(FULL) if r[k]), 3)]
        cells[stage][band] += 1
    return cells


def _group(events, reference):
    def compare(left, right, fields):
        return {k: _paired((e[left][k], e[right][k]) for e in events) for k in fields}

    routes = reference["routes"]
    paired = compare("first", "next", METRICS)
    for key in ("candidates", "shortlist", "selected"):
        counts = routes[key]
        before = paired[key]
        require(
            before["before"] == counts["first"]
            and before["after"] == counts["next"]
            and all(before[k] == counts[k] for k in ("both", "neither", "gains", "losses")),
            "Inconsistent timing replay counts",
        )
    return dict(
        queries=len(events),
        native_outcome_by_full_rank={k: _cross(e[k] for e in events) for k in ("first", "next")},
        native_to_full_top2={
            k: _paired((e[k]["selected"], e[k]["full_top2"]) for e in events)
            for k in ("first", "next")
        },
        first_to_next=paired,
        next_to_edited=compare("next", "edited", METRICS),
        first_to_next_common_pool=compare("first", "common", FULL),
        next_common_to_all=compare("common", "next", FULL),
        first_reference={
            k: {m: routes[k][m] for m in ("first", "published_gpu_first", "cpu_minus_gpu_first")}
            for k in FIELDS
        },
    )


def summarize(events, gpu):
    require(
        set(events) == set(LANGUAGES) and all(len(events[d]) == 20 for d in LANGUAGES),
        "Incomplete development panel",
    )
    reference = replay.summarize({d: [e["reference"] for e in events[d]] for d in LANGUAGES}, gpu)
    result = dict(
        domains={d: _group(events[d], reference["domains"][d]) for d in LANGUAGES},
        overall=_group([e for d in LANGUAGES for e in events[d]], reference["overall"]),
        published_domain_counts_match=reference["published_domain_counts_match"],
    )
    return result, reference
