"""Separate routing from checking the chosen phrase and from scoring."""

from typing import NamedTuple

from bridge_probe.conditional import ConditionalIndex
from layout_transfer.panel import require
from phrase_index import oracle as routes
from posting_check import fixtures, guard as pair_check

from . import guard, matching, oracle

ARMS = ("original", "pair", "one", "two", "exact")


class Verdict(NamedTuple):
    accepts: tuple
    probes: int
    pair_rows: int
    pair_pages: int
    rows: int
    one_pages: int
    two_pages: int
    minimum: int


class Proposal(NamedTuple):
    pair: tuple
    staged: int
    alignment: tuple | None
    verdict: Verdict | None


def _verify_pair(prefix, pair, staged):
    """Reconstruct the two final slots of P0R0 from the raw history."""
    raw = prefix.reshape(-1, 16)
    q = tuple(raw[-1].tolist())
    history = raw[:-1]
    candidates = set(routes._postings(history, q)[0]) - {-1}
    pages = {i: tuple(history[i].tolist()) for i in candidates}
    rank = routes._rank(candidates, routes._scores(q, pages), False, len(history))
    require(pair == rank and len(candidates) == staged, "lexical lookup mismatch")


def _check(old, new, perfect):
    require(
        (new.pairs, new.buckets) == (old.pairs, old.buckets)
        and 4 <= new.pairs <= 11
        and 1 <= new.buckets <= new.pairs
        and new.minimum >= 1
        and 0 <= old.raw_pages <= old.posting_rows <= old.buckets
        and new.posting_rows == int(new.minimum in (2, 3))
        and new.raw_one == int(new.minimum == 2)
        and (new.raw_two in (0, 2) if new.minimum == 3 else new.raw_two == new.raw_one)
        and (not new.one or new.minimum <= 2)
        and (not new.two or (new.minimum <= 3 and new.raw_two == new.minimum - 1)),
        "inconsistent cost or acceptance bounds",
    )
    accepted = (old.original, old.bounded, new.one, new.two, perfect)
    require(tuple(sorted(accepted)) == accepted, "nonnested or incorrect acceptance")
    return Verdict(
        accepted,
        new.buckets,
        old.posting_rows,
        old.raw_pages,
        new.posting_rows,
        new.raw_one,
        new.raw_two,
        new.minimum,
    )


def check(prefix, index, source, start, length):
    """The full scans below audit the decisions. They cannot change any acceptance."""
    old = pair_check.assess(index, source, start, length)
    new = guard.assess(index, source, start, length)
    a = fixtures.oracle(fixtures.Case("verification", prefix, source, start, length))
    b = oracle.assess(prefix, source, start, length)
    perfect = b.pop("exact")
    require(not a.pop("exact") or perfect, "pair uniqueness implies run uniqueness")
    require(a == old._asdict() and b == new._asdict(), "bounded or original check mismatch")
    return _check(old, new, perfect)


def read(prefix):
    """Label-free interface. Never accept a shorter fallback after a tie."""
    index = ConditionalIndex().extend(prefix)
    pair, staged = index._lexical(index.tokens[index.size - 1])
    alignment = matching.match(prefix, pair)
    verdict = None if alignment is None else check(prefix, index, *alignment[:3])
    _verify_pair(prefix, pair, staged)
    require(alignment == oracle.match(prefix, pair), "alignment mismatch")
    return Proposal(pair, staged, alignment, verdict), index
