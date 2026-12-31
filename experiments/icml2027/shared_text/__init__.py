"""Unsealed four-domain text diagnostic, using the same byte strings for every model."""

from collections import Counter

from qwen4b.diagnostic import WIDTH, TARGET, digest, cases, check, summarize

PANEL = "a3c6a92a861ad2d8f3b47816bda943abada4b577ed04054a35c214d36245df44"
BYTES = dict(english=4479, chinese=3867, math=3721, qa=3245)


def verify(subset):
    totals = Counter()
    for meta, seq in subset:
        check(
            len(seq) == WIDTH and 0 <= min(seq) <= max(seq) < 248044, "unexpected input"
        )
        totals[meta["domain"]] += meta["nbytes"]
    check(
        len(subset) == 16
        and totals == BYTES
        and digest([r for r, _ in subset]) == PANEL,
        "wrong shared text, order or byte count",
    )
    return subset


def texts(pilot, primary, base):
    return verify(list(cases(pilot, primary, base)))


def report(rows):
    result = summarize(rows)
    check(
        result["panel"] == PANEL
        and result["documents"] == 16
        and result["targets"] == TARGET
        and result["width"] == WIDTH
        and {k: v["bytes"] for k, v in result["domains"].items()} == BYTES,
        "mismatched development sample",
    )
    return result
