"""Case-free accounting. This module has no model or data loader dependencies."""

from collections import Counter
import math
from typing import NamedTuple


LENGTHS = (4096, 16384)
WIDTH = 4
BETA = 0.5
VOCAB = 248070


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def location(index):
    require(type(index) is int and 0 <= index < 16, "invalid block index")
    return LENGTHS[index // 8], index % 8


def winner(scores):
    """Rank only complete blocks. Order is length first, then chronological block."""
    require(
        len(scores) == 16 and all(v is None or type(v) is int for v in scores),
        "expected 16 frozen scores per document",
    )
    peak = max((v for v in scores if v is not None), default=None)
    if peak is None:
        return None, ()
    tied = tuple(i for i, v in enumerate(scores) if v == peak)
    return min(tied, key=location), tied


def conflicts(best, peak, expected):
    higher = {d for d, v in best.items() if v > peak}
    tied = {d for d, v in best.items() if v == peak}
    require(
        len(higher) == expected["documents_strictly_higher"] == 56
        and len(tied) == expected["documents_tied"] == 0,
        "changed ordering counts",
    )
    return higher


def partition(eligible, fit, separate):
    """Membership must match before the two descriptions can share one summary."""
    require(fit == separate and len(fit) == 56 and fit <= eligible, "different conflict sets")
    return fit, eligible - fit


def check_prefix(document, index, item):
    """Verify the frozen feed against the same row and its length-relative page IDs."""
    length, block = location(index)
    start = len(document) - length
    cut = len(document) - 256 + 32 * block
    visible, pages, positions = item
    require(
        len(document) == 16384
        and len(pages) == len(positions) == 2
        and list(visible) == list(document[cut - 16 : cut]),
        "misordered document or suffix block",
    )
    a, b = map(int, positions)
    require(a >= 0 and a != b, "invalid protected pair")
    for page, pos in zip(pages, (a, b), strict=True):
        require(-1 <= pos < (cut - start) // 16 - 1, "page outside committed history")
        i = start + pos * 16
        expected = [-1] * 16 if pos == -1 else list(document[i : i + 16])
        require(list(page) == expected, "misaligned length or page")


def targets(document, index):
    _, block = location(index)
    require(len(document) == 16384, "bad document width")
    cut = len(document) - 256 + 32 * block
    return list(map(int, document[cut : cut + WIDTH]))


class Slot(NamedTuple):
    correct: bool
    unsupported: bool
    all_mass_correct: bool
    ceiling: float


def slot(proposal, gold, ids, values):
    """Retain the frozen proposal. Sum all lanes, including repeated IDs."""
    require(
        type(proposal) is type(gold) is int
        and min(proposal, gold) >= 0
        and max(proposal, gold) < VOCAB
        and len(ids) == len(values) == 32,
        "ineligible proposal or malformed target",
    )
    lanes = tuple(zip(ids, values, strict=True))
    require(
        all(
            type(i) is int
            and -1 <= i < VOCAB
            and math.isfinite(v)
            and v >= 0
            and (i != -1 or v == 0)
            for i, v in lanes
        )
        and any(i == proposal and v > 0 for i, v in lanes),
        "invalid copy address",
    )
    m = math.fsum(values)
    require(0 < m <= 1 + 32 * math.ulp(1.0), "invalid total mass")
    a = math.fsum(v for i, v in lanes if i == gold)
    # Avoid rounding a tiny wrong-ID contribution to zero in the subtraction M - A.
    wrong = math.fsum(v for i, v in lanes if i != gold)
    require(math.isclose(a + wrong, m, rel_tol=4 * math.ulp(1.0)), "inconsistent address mass")
    return Slot(proposal == gold, a == 0, wrong == 0, -math.log1p(-BETA * wrong))


class Block(NamedTuple):
    document: int
    index: int
    slots: tuple


def slot_summary(slots):
    n = len(slots)
    missing = sum(s.unsupported for s in slots)
    pure = sum(s.all_mass_correct for s in slots)
    harm = math.fsum(s.ceiling for s in slots if s.unsupported)
    upper = math.fsum(s.ceiling for s in slots)
    return dict(
        slots=n,
        top_correct=sum(s.correct for s in slots),
        unsupported_harm=missing,
        all_mass_correct=pure,
        mixed_mass=n - missing - pure,
        unsupported_penalty_nats=harm,
        ceiling_nats=upper,
        unsupported_penalty_per_selected_slot=harm / n if n else None,
        ceiling_per_selected_slot=upper / n if n else None,
    )


def summarize(blocks):
    require(
        all(len(b.slots) == WIDTH for b in blocks)
        and len({(b.document, b.index) for b in blocks}) == len(blocks),
        "incomplete or repeated block",
    )
    supported = Counter(sum(not s.unsupported for s in b.slots) for b in blocks)
    return dict(
        documents=len({b.document for b in blocks}),
        blocks=len(blocks),
        blocks_by_length={str(n): sum(location(b.index)[0] == n for b in blocks) for n in LENGTHS},
        four_correct=sum(all(s.correct for s in b.slots) for b in blocks),
        support=dict(
            zero=supported[0],
            partial=sum(supported[i] for i in range(1, WIDTH)),
            full=supported[WIDTH],
        ),
        total=slot_summary([s for b in blocks for s in b.slots]),
        by_slot=[slot_summary([b.slots[j] for b in blocks]) for j in range(WIDTH)],
    )


class Panel:
    """One global document ordinal per 16-block group. Only selected outcomes are retained."""

    def __init__(self, cutoff, role):
        require(role in ("calibration", "natural"), "wrong ordinary role")
        self.role = role
        require(type(cutoff) is int and cutoff > 0, "expected positive frozen cutoff")
        self.cutoff = cutoff
        self.seen = 0
        self.best = {}
        self.maxima = {}
        self.ties = {}
        self.active = []

    def record(self, ordinal, scores, observe):
        require(ordinal == self.seen, "missing or repeated document")
        self.seen += 1
        index, tied = winner(scores)
        if index is None:
            return
        self.best[ordinal] = scores[index]
        self.ties[ordinal] = tied
        # No target label enters the ranking. Later prefixes can contain earlier answers.
        accepted = {i for i, v in enumerate(scores) if v is not None and v > self.cutoff}
        if self.role == "natural" and not accepted:
            return
        for i in sorted(accepted | {index}):
            b = Block(ordinal, i, observe(i))
            if i == index:
                self.maxima[ordinal] = b
            if i in accepted:
                self.active.append(b)

    def selected(self, documents):
        result = summarize([self.maxima[d] for d in sorted(documents)])
        result["tied_maximum_documents"] = sum(len(self.ties[d]) > 1 for d in documents)
        result["ties_across_lengths"] = sum(
            len({location(i)[0] for i in self.ties[d]}) > 1 for d in documents
        )
        return result

    def actual(self):
        docs = {b.document for b in self.active}
        require(docs == {d for d, v in self.best.items() if v > self.cutoff}, "wrong active set")
        return dict(
            active_document_maxima=self.selected(docs),
            all_activated=summarize(self.active),
            activated_by_length={
                str(n): summarize([b for b in self.active if location(b.index)[0] == n])
                for n in LENGTHS
            },
        )
