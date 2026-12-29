"""Distances and outcomes for independently regraded original-key witnesses."""

from collections import Counter

import numpy as np
from claim_audit.distance import FIELDS
from confirmation.contract import ROLES
from data import check
from evaluation import decision, long_context as memory

WIDTH = 524288
FAR = 262144
DEPTHS = tuple(range(5, 10))
DOCS = 20
BUDGETS = decision.BASES
LANGUAGES = memory.LANGUAGES
COLUMNS = ("original", "replacement", "unrelated")
ORDER = ("first", "exact", "removed", "latest", "stale", "unrelated_before", "unrelated")


def depth(gap):
    """Original definition. Bucket 5 excludes the exact half-span threshold."""
    return 10 * gap // WIDTH


def limits(d):
    check(type(d) is int and 0 <= d < 10, "invalid depth")
    lo = (d * WIDTH + 9) // 10
    hi = ((d + 1) * WIDTH + 9) // 10 - 1
    if d == 5:
        lo = FAR + 1
    return [lo, hi]


def placement(gap, latest, d):
    """Reconstruct each end-of-record to start-of-query distance on the page grid."""
    check(
        all(type(v) is int for v in (gap, latest, d))
        and d in DEPTHS
        and gap > FAR
        and depth(gap) == d,
        "invalid primary gap",
    )
    # The final answer block occupies 32 slots. The query begins eight slots earlier.
    query = WIDTH - 40
    start = query - gap - 12
    revision = start + 16 * ((query - start) // 32)
    check(
        16 <= start < WIDTH - 192
        and start % 16 == 0
        and start + 32 <= revision
        and revision + 16 <= query
        and latest == query - (revision + 12)
        and 0 < latest <= FAR,
        "inconsistent replacement placement",
    )
    return gap, latest, query - (start + 16 + 12)


def geometry():
    """Exhaust the public 16-position grid. No positions from any sealed case."""
    check(
        memory.FAR == FAR
        and memory.CAPS[-1] == WIDTH
        and FIELDS == ORDER
        and ROLES == ("candidate", "control")
        and BUDGETS == ("positions", "gpu_hours")
        and memory.CONDITIONS
        == ("intact", "removed", "updated", "unrelated_before", "unrelated_after"),
        "changed parent protocol",
    )
    primary = np.arange(WIDTH - 52 - 16, FAR, -16, dtype=np.int64)
    latest = primary - 16 * ((primary + 12) // 32)
    other = primary - 16
    check(
        int(latest.max()) == 262108 and int((other <= FAR).sum()) == 1,
        "changed intervention geometry",
    )
    return dict(
        possible_original_gaps=int(len(primary)),
        legal_ranges={
            name: [int(g.min()), int(g.max())]
            for name, g in zip(COLUMNS, (primary, latest, other), strict=True)
        },
        legal_remote_replacements=int((latest > FAR).sum()),
        legal_unrelated_outside_far=int((other <= FAR).sum()),
    )


def _panel(arm):
    rows = [r for r in arm["memory"] if r["gap"] > FAR]
    check(
        len(rows) == len(LANGUAGES) * len(DEPTHS) * DOCS
        and all(
            r["span"] == WIDTH and r["domain"] in LANGUAGES and r["depth"] in DEPTHS for r in rows
        )
        and all(len({r[k] for r in rows}) == len(rows) for k in ("source", "families", "prompt")),
        "incomplete or reused distant cohort",
    )
    counts = Counter((r["domain"], r["depth"]) for r in rows)
    check(
        all(counts[language, d] == DOCS for language in LANGUAGES for d in DEPTHS),
        "unbalanced distant strata",
    )
    return sorted(rows, key=lambda r: (LANGUAGES.index(r["domain"]), r["depth"], r["source"]))


def alignment(comparisons, seeds):
    """Only use after the parent has verified the full schedule and all blind answers."""
    check(set(comparisons) == set(BUDGETS) and len(set(seeds)) == len(seeds), "unmatched design")
    axes = (len(LANGUAGES), len(DEPTHS), DOCS)
    bits = np.empty((len(BUDGETS), len(ROLES), len(seeds), *axes, len(ORDER)), dtype=np.int8)
    shared = None
    gaps = None
    for b, basis in enumerate(BUDGETS):
        pairs = comparisons[basis]
        check(tuple(i["seed"] for i in pairs) == seeds, "unregistered seed order")
        for s, pair in enumerate(pairs):
            for j, role in enumerate(ROLES):
                rows = _panel(pair[role])
                current = [
                    tuple(
                        r[k]
                        for k in (
                            "domain",
                            "depth",
                            "source",
                            "families",
                            "prompt",
                            "seed",
                            "gap",
                            "latest_gap",
                        )
                    )
                    for r in rows
                ]
                if shared is None:
                    shared = current
                    gaps = np.array(
                        [placement(r["gap"], r["latest_gap"], r["depth"]) for r in rows],
                        dtype=np.int64,
                    ).reshape(*axes, len(COLUMNS))
                check(current == shared, "independent or shifted arm draws")
                check(
                    all(
                        all(type(r[k]) is int and r[k] in (0, 1) for k in ORDER)
                        and r["latest"] + r["stale"] <= 1
                        for r in rows
                    ),
                    "invalid distant outcome",
                )
                bits[b, j, s] = np.array(
                    [[r[k] for k in ORDER] for r in rows], dtype=np.int8
                ).reshape(*axes, len(ORDER))
    return bits, gaps


def _events(rows, channel):
    """rows[seed, document, field]. Every count retains its actual denominator."""
    if rows.shape[1] == 0:
        return None
    counts = rows.reshape(-1, len(ORDER))
    first, intact, removed, latest, stale, before, after = counts.T
    base = dict(trials=len(counts))
    if channel == "original":
        return dict(
            **base,
            initial_slot_zero=int(first.sum()),
            intact=int(intact.sum()),
            removed=int(removed.sum()),
            intact_only=int((intact > removed).sum()),
            removed_only=int((removed > intact).sum()),
        )
    if channel == "replacement":
        return dict(
            **base,
            latest=int(latest.sum()),
            stale=int(stale.sum()),
            neither=len(latest) - int(latest.sum() + stale.sum()),
        )
    check(channel == "unrelated", "unknown intervention")
    n = int(before.sum())
    preserved = int((before * after).sum())
    return dict(
        **base,
        before=n,
        after=int(after.sum()),
        preserved=preserved,
        lost=n - preserved,
        preservation_rate=preserved / n if n else None,
    )


def _pointwise(v, mask, channel):
    """Supplementary effects conditional on each observed distance group."""
    n = int(mask.sum())
    if n < 2:
        return None
    if channel == "original":
        x = v[..., ORDER.index("stale")]
        metric = "stale_after_closer_revision"
    elif channel == "replacement":
        x = v[..., ORDER.index("latest")]
        metric = "latest_at_replacement"
    else:
        x = v[..., ORDER.index("unrelated")] - v[..., ORDER.index("unrelated_before")]
        metric = "unrelated_after_minus_before"
    # Within an actual-distance bin the observed cases each have equal weight.
    paired = decision.paired(x[:, :, mask].transpose(1, 2, 0), [0] * n)
    return dict(metric=metric, paired=paired)


def interventions(values, gaps):
    """Re-bin the independently regraded trials by each answer-bearing record's gap."""
    # One language and budget. [role, seed, original depth, document, field].
    v = values.reshape(len(ROLES), values.shape[1], -1, len(ORDER))
    report = {}
    for column, channel in enumerate(COLUMNS):
        actual = gaps[..., column].reshape(-1)
        remote = actual > FAR

        def summarize(mask, pointwise=False):
            count = int(mask.sum())
            return dict(
                documents=count,
                counts={
                    role: _events(v[r][:, mask], channel) if count >= 2 else None
                    for r, role in enumerate(ROLES)
                },
                pointwise_intervention=_pointwise(v, mask, channel) if pointwise else None,
            )

        bins = [dict(depth=d, **summarize(depth(actual) == d, True)) for d in range(10)]
        check(
            sum(x["documents"] for x in bins) == len(actual) and not (actual == FAR).any(),
            "ambiguous intervention distance",
        )
        report[channel] = dict(
            by_actual_depth=bins, remote=summarize(remote), closer=summarize(~remote)
        )
    check(
        report["replacement"]["remote"]["documents"] == 0,
        "revised value cannot be remote in this design",
    )
    return report
