"""Generated eligible runs and a literal page census, independent of the index."""

from random import Random
from typing import NamedTuple

import numpy as np


class Case(NamedTuple):
    name: str
    prefix: np.ndarray
    source: int
    start: int
    length: int


def _bin(pair):
    left, right = pair
    return ((left * 1000003) ^ (right * 104729)) % 1048576


def _pairs(ids):
    return zip(ids, ids[1:])


def _catalogue():
    """Match unrelated generated bigrams by a direct table of occupied retrieval bins."""
    rng = Random(20261230)
    ids = rng.sample(range(10000, 115000), 8192)
    examples = {_bin(pair): pair for pair in zip(ids[::2], ids[1::2])}
    stream = rng.sample(range(120000, 240000), 16384)
    key = [stream[0]]
    bins = []
    for token in stream[1:]:
        slot = _bin((key[-1], token))
        if slot in examples and slot not in bins:
            key.append(token)
            bins.append(slot)
            if len(bins) == 11:
                return tuple(key), tuple(examples[b] for b in bins)
    raise ValueError("incomplete generated bigram catalogue")


def _page(placements, role, bins):
    """Use disjoint padding and avoid incidental bucket hits next to padding."""
    template = [None] * 16
    for offset, ids in placements:
        stop = offset + len(ids)
        if not 0 <= offset < stop <= 16 or any(x is not None for x in template[offset:stop]):
            raise ValueError("overlapping or truncated fixture")
        template[offset:stop] = ids
    for fill in range(role, 10000, 4):
        row = [fill if x is None else x for x in template]
        if not any(fill in pair and _bin(pair) in bins for pair in _pairs(row)):
            return row
    raise ValueError("unavailable padding")


def _make(name, key, *edits, pages=4, source=0, start=0, visible=0):
    """Append a complete visible page, keeping four continuation IDs in the source."""
    bins = {_bin(p) for p in _pairs(key)}
    data = [_page([], 0, bins)] * pages
    placements = {source: [(start, (*key, 244000, 244001, 244002, 244003))]}
    for page, offset, ids in edits:
        if not 0 <= page < pages - 1:
            raise ValueError("edit must refer to history")
        placements.setdefault(page, []).append((offset, ids))
    for page, items in placements.items():
        data[page] = _page(items, 1 if page == source else 2, bins)
    data[-1] = _page([(visible, key)], 3, bins)
    prefix = np.asarray(data, dtype=np.int64).reshape(-1)
    prefix.setflags(write=False)
    return Case(name, prefix, source, start, len(key))


def cases():
    """Cross every legal source placement with no hit, a shared bin and a real repeat."""
    key, others = _catalogue()
    number = 0
    for length in range(5, 13):
        for start in range(13 - length):
            run = key[:length]
            index = number % (length - 1)
            label = f"{length}-{start}"
            options = dict(source=2 * (number % 2), start=start, visible=number % (17 - length))
            yield _make("clean-" + label, run, **options)
            for kind, pair in (("unrelated", others[index]), ("repeat", run[index : index + 2])):
                yield _make(kind + "-" + label, run, (1, number % 15, pair), **options)
            number += 1

    # Duplicate occurrences on one page, including inside the matched run.
    yield _make("periodic", key[:4] * 2)
    yield _make("same-source-repeat", key[:6], (0, 14, key[:2]))
    yield _make("same-source-unrelated", key[:6], (0, 14, others[0]))
    yield _make("one-page-many-hits", key, (1, 0, others[0]), (1, 7, others[1]), (1, 14, others[0]))
    yield _make("one-page-real-hit", key, (1, 0, others[0]), (1, 7, key[2:4]), (1, 14, others[0]))
    yield _make("across-pages", key, (1, 15, key[:1]), (2, 0, key[1:2]))

    # Two different pairs in the same source run occupy a single bucket.
    shared = (*key[:2], *others[0], *key[4:6])
    yield _make("shared-in-run", shared)
    yield _make("shared-first-repeated", shared, (1, 3, key[:2]))
    yield _make("shared-second-repeated", shared, (1, 3, others[0]))

    # Full read budget even when the very first extra page contains a real match.
    separate = [(i + 1, i, pair) for i, pair in enumerate(others)]
    yield _make("eleven-pages", key, *separate, pages=13)
    yield _make("eleven-with-repeat", key, (1, 0, key[:2]), *separate[1:], pages=13)
    for source in (0, 2, 4):
        # Another two-entry row must remain unread once any row overflows.
        for kind, pair in (("unrelated", others[0]), ("real", key[:2])):
            yield _make(
                f"overflow-{kind}-{source}",
                key,
                (1, 0, others[0]),
                (3, 13, pair),
                (5, 4, others[1]),
                pages=7,
                source=source,
            )

    # Place relevant pages on opposite sides of aligned append boundaries.
    for pages, edge in ((256, 128), (1024, 256), (1024, 512)):
        yield _make(f"edge-{edge}", key, (edge, 14, others[2]), pages=pages, source=edge - 1)
        yield _make(f"reverse-{edge}", key, (edge - 1, 0, others[2]), pages=pages, source=edge)
    yield _make("last-history", key, (0, 14, others[0]), pages=1024, source=1022, visible=4)


def oracle(case):
    """Rebuild distinct page sets per exact pair and per retrieval bin from raw history."""
    flat = case.prefix
    if (
        flat.ndim != 1
        or flat.dtype != np.int64
        or len(flat) % 16
        or not 32 <= len(flat) <= 16384
        or not 0 <= case.source < len(flat) // 16 - 1
        or not 5 <= case.length <= 12
        or not 0 <= case.start <= 12 - case.length
        or flat.min() < 0
        or flat.max() >= 248070
    ):
        raise ValueError("invalid generated prefix")
    *history, visible = flat.reshape(-1, 16).tolist()
    run = history[case.source][case.start : case.start + case.length]
    matched = set(_pairs(run))
    if len(matched) < 4 or not any(visible[i : i + len(run)] == run for i in range(17 - len(run))):
        raise ValueError("ineligible match")

    pages = {_bin(pair): set() for pair in matched}
    exact = {pair: set() for pair in matched}
    for i, row in enumerate(history):
        for pair in _pairs(row):
            if pair in exact:
                exact[pair].add(i)
            slot = _bin(pair)
            if slot in pages:
                pages[slot].add(i)
    overflow = any(len(indices) > 2 for indices in pages.values())
    reads = [] if overflow else [v for v in pages.values() if len(v) == 2]
    others = set().union(*reads) - {case.source}
    nominated = {pair for i in others for pair in _pairs(history[i])}
    return dict(
        original=all(ids == {case.source} for ids in pages.values()),
        bounded=not overflow and matched.isdisjoint(nominated),
        exact=all(ids == {case.source} for ids in exact.values()),
        pairs=len(matched),
        buckets=len(pages),
        posting_rows=len(reads),
        raw_pages=len(others),
        overflow=overflow,
    )
