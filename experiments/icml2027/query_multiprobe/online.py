"""Chronological, depth-capped angular postings. No full-history search or grading."""

from collections import deque
from dataclasses import dataclass
import math

from query_replay.binding import require

DEPTH = {"exact": 16, "singles": 4, "cube": 2}


def buckets(policy, margins):
    """Bit i corresponds to column i of a single 12-column projection table."""
    require(
        policy in DEPTH
        and len(margins) == 12
        and all(type(x) in (float, int) and math.isfinite(x) for x in margins),
        "Invalid angular query",
    )
    base = sum(1 << i for i, x in enumerate(margins) if x >= 0)
    if policy == "exact":
        return (base,)
    weak = sorted(range(12), key=lambda i: (abs(margins[i]), i))[:3]
    masks = [1 << i for i in weak]
    if policy == "singles":
        return (base, *(base ^ bit for bit in masks))
    probes = [base]
    for bit in masks:
        probes = probes + [code ^ bit for code in probes]
    return tuple(probes)


@dataclass(frozen=True)
class Read:
    posted: frozenset
    ranked: tuple
    probes: int
    empty: int
    entries: int

    def work(self):
        return dict(
            bucket_probes=self.probes,
            empty_probes=self.empty,
            posting_entries=self.entries,
            distinct_postings=len(self.posted),
            fallback_ids=len(self.ranked) - len(self.posted),
            scored_candidates=len(self.ranked),
        )


class Index:
    """Store the newest legal postings only. The caller withholds recency at insertion."""

    def __init__(self, policy):
        require(policy in DEPTH, "Unknown lookup policy")
        self.policy = policy
        self.tables = tuple({} for _ in range(4))
        self.count = 0

    def append(self, codes):
        require(
            len(codes) == 4 and all(type(k) is int and 0 <= k < 4096 for k in codes),
            "Invalid page codes",
        )
        for table, code in zip(self.tables, codes, strict=True):
            queue = table.get(code)
            if queue is None:
                queue = table[code] = deque(maxlen=DEPTH[self.policy])
            queue.appendleft(self.count)
        self.count += 1

    def read(self, margins, score):
        require(len(margins) == 4 and self.count > 0, "Empty prefix or wrong table count")
        probes = empty = entries = 0
        posted = set()
        for table, projection in zip(self.tables, margins, strict=True):
            addresses = buckets(self.policy, projection)
            require(len(addresses) == len(set(addresses)), "Repeated probe")
            for key in addresses:
                probes += 1
                queue = table.get(key, ())
                empty += int(not queue)
                require(len(queue) <= DEPTH[self.policy], "Oversized posting list")
                for page in queue:
                    entries += 1
                    posted.add(page)
        candidates = posted.copy()
        for page in (self.count - 1, self.count - 2):
            if page >= 0 and len(candidates) < 2:
                candidates.add(page)
        ids = tuple(sorted(candidates))
        require(
            probes * DEPTH[self.policy] == 64
            and entries <= 64
            and 1 <= len(ids) <= 64
            and 0 <= ids[0] <= ids[-1] < self.count,
            "Over-budget or inadmissible lookup",
        )
        values = score(ids)
        require(
            len(values) == len(ids)
            and all(type(x) in (int, float) and math.isfinite(x) for x in values),
            "Invalid candidate scores",
        )
        ranked = tuple(i for _, i in sorted((-v, i) for i, v in zip(ids, values, strict=True)))
        return Read(frozenset(posted), ranked, probes, empty, entries)
