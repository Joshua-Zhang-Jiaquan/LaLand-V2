"""Paired training summaries. All document identities remain local to the computation."""

from dataclasses import dataclass
from math import log
from .core import LENGTHS, ROWS, PER_ROW, RULES, Scores, require

TASKS = ("span", "related", "math", "update")


def correct(ids, truth):
    require(
        len(ids) == len(truth) == 4 and all(type(z) is int for z in (*ids, *truth)),
        "invalid labels",
    )
    n = sum(t >= 0 for t in truth)
    require(
        1 <= n <= 4 and all(0 <= z < 248070 for z in truth[:n]) and all(z == -2 for z in truth[n:]),
        "wrong reply padding",
    )
    return all(z == t for z, t in zip(ids[:n], truth[:n], strict=True))


def support_bucket(z):
    if z.support == 0:
        return "unseen"
    if z.support == 1:
        return "one"
    return "two_to_seven" if z.support < 8 else "at_least_eight"


@dataclass(frozen=True)
class Answer:
    task: str
    first: bool
    key: bytes
    values: Scores | None
    passed: tuple
    correct: bool


def paired(flags):
    n = len(flags)
    both = sum(a and b for a, b in flags)
    a_only = sum(a and not b for a, b in flags)
    b_only = sum(b and not a for a, b in flags)
    return dict(
        affine=both + a_only,
        lookup=both + b_only,
        both=both,
        affine_only=a_only,
        lookup_only=b_only,
        neither=n - both - a_only - b_only,
        lookup_minus_affine=b_only - a_only,
    )


def row_counts(rows):
    eligible = [r for r in rows if r.values is not None]
    hit = paired([tuple(v and r.correct for v in r.passed) for r in rows])
    wrong = paired([tuple(v and not r.correct for v in r.passed) for r in rows])
    return dict(
        queries=len(rows),
        eligible=len(eligible),
        eligible_correct=sum(r.correct for r in eligible),
        accepted_correct=hit,
        accepted_wrong=wrong,
    )


def answers(rows):
    require(
        len(rows) == 16384 and {r.task for r in rows} == set(TASKS), "wrong audit size or tasks"
    )
    for start in range(0, len(rows), 16):
        doc = rows[start : start + 16]
        require(
            len({r.task for r in doc}) == 1 and [r.first for r in doc] == [True] + [False] * 15,
            "wrong first query or task grouping",
        )
    for r in rows:
        require(
            type(r.correct) is bool
            and len(r.passed) == 2
            and all(type(v) is bool for v in r.passed)
            and (r.values is not None or not any(r.passed))
            and (not r.passed[1] or r.values.support > 0),
            "invalid accepted question",
        )
    accepted = {}
    eligible = [r for r in rows if r.values is not None]
    for j, rule in enumerate(RULES):
        one = {}
        for name in ("unseen", "one", "two_to_seven", "at_least_eight"):
            group = [r for r in eligible if r.passed[j] and support_bucket(r.values) == name]
            one[name] = dict(
                accepted=len(group),
                distinct_keys=len({r.key for r in group}),
                correct=sum(r.correct for r in group),
            )
        accepted[rule] = one
    counts = row_counts(rows)
    for rule, parts in accepted.items():
        require(
            sum(d["correct"] for d in parts.values()) == counts["accepted_correct"][rule]
            and sum(d["accepted"] - d["correct"] for d in parts.values())
            == counts["accepted_wrong"][rule],
            "support totals",
        )
    return dict(
        all=counts,
        first_query=row_counts(rows[::16]),
        by_task={k: row_counts([r for r in rows if r.task == k]) for k in TASKS},
        eligible_by_key={
            k: row_counts([r for r in eligible if (r.values.support > 0) == flag])
            for k, flag in (("seen", True), ("unseen", False))
        },
        accepted_by_support=accepted,
        contrast_per_query=counts["accepted_correct"]["lookup_minus_affine"] / len(rows),
    )


def union(passed):
    return tuple(any(h) for h in zip(*passed, strict=True))


def ordinary(scores, gate):
    require(
        len(scores) == ROWS and all(len(doc) == PER_ROW for doc in scores),
        "incomplete plain sample",
    )
    chosen = [[gate.choose(z) for z in doc] for doc in scores]
    docs = paired([union(line) for line in chosen])
    out = {}
    for j, length in enumerate(LENGTHS):
        slice_ = slice(8 * j, 8 * (j + 1))
        items = [z for d in scores for z in d[slice_]]
        switches = [v for line in chosen for v in line[slice_]]
        totals = paired(switches)
        eligibility = {}
        for k, flag in (("seen", True), ("unseen", False)):
            subset = [
                v
                for z, v in zip(items, switches, strict=True)
                if z is not None and (z.support > 0) == flag
            ]
            eligibility[k] = dict(blocks=len(subset), activated=paired(subset))
        require(
            eligibility["unseen"]["activated"]["lookup"] == 0
            and sum(v["blocks"] for v in eligibility.values()) == sum(x is not None for x in items),
            "plain key coverage",
        )
        out[str(length)] = dict(
            blocks=len(items),
            activated_blocks=totals,
            activated_documents=paired([union(line[slice_]) for line in chosen]),
            eligible_by_key=eligibility,
            nll_ceiling_per_suffix_token={k: 4 * log(2) * totals[k] / (ROWS * 256) for k in RULES},
        )
    return dict(
        documents=ROWS,
        activated_union=docs,
        meets_two_document_target={k: docs[k] <= 2 for k in RULES},
        by_length=out,
    )
