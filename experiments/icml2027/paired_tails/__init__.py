"""Proof-carrying, length-only plans for a paired training curriculum."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json

WIDTH = 524_288
BURN = 262_145
GUARD = 266_240
TILE = 4096
DOMAINS = ("en", "zh", "math", "qa")
FIRST = 11651
LAST = 11778
BATCH = 16


def need(ok):
    if not ok:
        raise ValueError("inconsistent or ineligible training metadata")


@dataclass(frozen=True, order=True)
class Tail:
    source: str
    group: int
    offset: int
    take: int
    length: int

    def __post_init__(self):
        d, _, tag = self.source.partition("_")
        need(
            d in DOMAINS
            and tag
            and all(
                type(x) is int and x >= 0
                for x in (self.group, self.offset, self.take, self.length)
            )
        )
        need(0 < self.take <= WIDTH and self.take + BURN < self.length <= 1_048_576)

    @property
    def domain(self):
        return self.source.split("_", 1)[0]

    @property
    def identity(self):
        return (self.group, self.offset)

    @property
    def crop(self):
        return min(WIDTH, self.length - self.take) // TILE * TILE


@dataclass(frozen=True, order=True)
class Host:
    step: int
    row: int
    domain: str

    def __post_init__(self):
        need(
            self.domain in DOMAINS
            and type(self.step) is type(self.row) is int
            and FIRST <= self.step <= LAST
            and 0 <= self.row < BATCH
        )


@dataclass(frozen=True)
class Pair:
    first: Tail
    second: Tail
    a: Host
    b: Host

    @property
    def length(self):
        return min(self.first.crop, self.second.crop)

    @property
    def exchanged(self):
        return ((self.length - GUARD) // (2 * TILE)) * TILE

    @property
    def measured(self):
        return self.length - self.exchanged - GUARD

    def __post_init__(self):
        need(
            self.first.source == self.second.source
            and self.first.identity != self.second.identity
        )
        need(
            self.a.step == self.b.step
            and self.a.row < self.b.row
            and self.a.domain == self.b.domain == self.first.domain
        )
        need(
            self.length >= GUARD + 2 * TILE
            and 0 < self.exchanged <= self.measured
            and self.measured - self.exchanged in (0, TILE)
        )

    def spans(self, swap):
        """For each host yield source intervals as (parent, start, stop).

        A host's retained prefix is unchanged and is not part of the tail.
        Record intervals use zero-based offsets relative to that record.
        """
        need(type(swap) is bool)
        for host, x, y in (
            (self.a, self.first, self.second),
            (self.b, self.second, self.first),
        ):
            before = y if swap else x
            start = before.length - self.length
            end = x.length - self.length + self.exchanged
            need(start >= before.take and end >= x.take)
            yield host, (
                (before.identity, start, start + self.exchanged),
                (x.identity, end, x.length),
            )


def allocate(records, hosts):
    records = list(records)
    hosts = list(hosts)
    need(len(set(t.identity for t in records)) == len(records))
    need(len(set((x.step, x.row) for x in hosts)) == len(hosts))
    by_source = defaultdict(list)
    available = defaultdict(list)
    pending = defaultdict(list)
    for r in records:
        if r.crop >= GUARD + 2 * TILE:
            by_source[r.source].append(r)
    for group in by_source.values():
        group.sort(key=lambda x: (-x.crop, x.identity))
        for x, y in zip(group[::2], group[1::2]):
            pending[x.domain].append((-y.crop, x, y))
    for h in hosts:
        available[h.domain, h.step].append(h)
    result = []
    for d in DOMAINS:
        vacancies = []
        for step in range(FIRST, LAST + 1):
            h = sorted(available[d, step])
            vacancies.extend(zip(h[::2], h[1::2]))
        for (_, x, y), (a, b) in zip(sorted(pending[d]), vacancies):
            result.append(Pair(x, y, a, b))
    return result


def evidence(records, hosts, baseline, expected):
    need(set(expected) == set(baseline) == set(DOMAINS))
    pairs = allocate(records, hosts)
    seen = set()
    used = set()
    rows = {}
    commit = sha256()
    for d in DOMAINS:
        selected = [p for p in pairs if p.a.domain == d]
        candidates = [
            t for t in records if t.domain == d and t.crop >= GUARD + 2 * TILE
        ]
        vacancy = Counter(h.step for h in hosts if h.domain == d)
        count = Counter(t.source for t in candidates)
        need(
            expected[d] >= sum(vacancy.values())
            and 0 <= baseline[d] <= expected[d] * (WIDTH - BURN)
        )
        seats = sum(x // 2 for x in vacancy.values())
        usable = sum(x // 2 for x in count.values())
        need(len(selected) == min(seats, usable))
        for p in selected:
            for h in (p.a, p.b):
                need(h not in used and h in hosts)
                used.add(h)
            for t in (p.first, p.second):
                need(t.identity not in seen and t in candidates)
                seen.add(t.identity)
            left = list(p.spans(False))
            right = list(p.spans(True))
            need(left[0][1][0] == right[1][1][0] and left[1][1][0] == right[0][1][0])
            for (h, (x, y)), (k, (z, w)) in zip(left, right, strict=True):
                need(
                    h == k and x[0] == y[0] and x[2] == y[1] and y == w and z[0] != w[0]
                )
                need(
                    x[2] - x[1] == z[2] - z[1] == p.exchanged
                    and y[2] - y[1] == GUARD + p.measured
                )
                need(
                    WIDTH - p.measured - (WIDTH - p.length + p.exchanged - 1)
                    == GUARD + 1
                )
                line = [d, h.step, h.row, p.length, x, y, z, w]
                commit.update((json.dumps(line, separators=(",", ":")) + "\n").encode())
        total = expected[d] * WIDTH
        aligned = 2 * sum(p.length - BURN for p in selected)
        # Each exchanged prefix is less than the strict history boundary.
        exchanged = 2 * sum(
            max(0, p.exchanged - BURN) + max(0, p.length - p.exchanged - BURN)
            for p in selected
        )
        altered = 2 * sum(p.exchanged for p in selected)
        measured = 2 * sum(p.measured for p in selected)
        need(
            aligned - exchanged == altered
            and measured <= exchanged <= aligned
            and baseline[d] + aligned <= total
        )
        rows[d] = dict(
            ordinary_positions=total,
            native_strict=baseline[d],
            tails=sum(t.domain == d for t in records),
            long_enough=len(candidates),
            with_partner=2 * usable,
            host_pairs=seats,
            placed=2 * len(selected),
            replaced=2 * sum(p.length for p in selected),
            crossed=altered,
            measured=measured,
            intact_strict=baseline[d] + aligned,
            exchanged_strict=baseline[d] + exchanged,
        )
    total = {k: sum(r[k] for r in rows.values()) for k in rows["en"]}
    return dict(
        by_domain=rows,
        total=total,
        affected_updates=len(set(h.step for h in used)),
        min_target_distance=GUARD + 1 if pairs else None,
        schedule_sha256=commit.hexdigest(),
    )
