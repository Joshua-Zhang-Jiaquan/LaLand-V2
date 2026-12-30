"""Independent references for page-local matching and complete-phrase uniqueness."""

import numpy as np


def _pages(prefix):
    if (
        type(prefix) is not np.ndarray
        or prefix.ndim != 1
        or prefix.dtype != np.int64
        or not prefix.flags.c_contiguous
        or not 16 <= prefix.size <= 524288
        or prefix.size % 16
    ):
        raise ValueError("expected a contiguous int64 prefix of complete pages")
    return prefix.reshape(-1, 16)


def _check_ids(ids):
    if ids.min() < 0 or ids.max() >= (1 << 18):
        raise ValueError("expected 18-bit token IDs")


def match(prefix, pair):
    """Enumerate shared substrings by decreasing width on the nominated pages."""
    pages = _pages(prefix)
    if (
        type(pair) is not tuple
        or len(pair) != 2
        or any(type(i) is not int or not -1 <= i < len(pages) - 1 for i in pair)
        or pair[0] == pair[1] != -1
    ):
        raise ValueError("expected two distinct historical slots with -1 for missing pages")
    _check_ids(pages[-1])
    query = tuple(pages[-1].tolist())
    candidates = {}
    for source in pair:
        if source != -1:
            _check_ids(pages[source])
            candidates[source] = tuple(pages[source].tolist())

    for width in range(16, 4, -1):
        locations = {}
        for offset in range(17 - width):
            locations.setdefault(query[offset : offset + width], []).append(offset)
        found = None
        for source, page in candidates.items():
            for start in range(17 - width):
                end = start + width
                for offset in locations.get(page[start:end], ()):
                    if found is not None:
                        return None
                    found = (source, start, width, offset, page[end : end + 4])
        if found is not None:
            # Apply eligibility only after resolving ties across all alignments.
            run = query[found[3] : found[3] + width]
            if len(found[4]) != 4 or len(set(zip(run, run[1:]))) < 4:
                return None
            return found
    return None


def _unique(history, source, run):
    """Check every possible start on other pages without consulting any bucket."""
    width = len(run)
    rows, starts = np.nonzero(history[:, : 17 - width] == run[0])
    windows = history[rows[:, None], starts[:, None] + np.arange(width)]
    return not np.any((rows != source) & np.all(windows == run, axis=1))


def assess(prefix, source, start, length):
    """Reconstruct distinct page membership and simulate both bounded readers."""
    history = _pages(prefix)[:-1]
    if (
        any(type(i) is not int for i in (source, start, length))
        or not 0 <= source < len(history)
        or not 5 <= length <= 12
        or not 0 <= start <= 12 - length
    ):
        raise ValueError("expected a historical run with room for four following IDs")
    _check_ids(history)
    run = tuple(history[source, start : start + length].tolist())
    pairs = len(set(zip(run, run[1:])))
    if pairs < 4:
        raise ValueError("expected four or more distinct bigrams")

    # Recreate the 20-bit lookup directly from adjacent raw IDs. Each page
    # contributes 15 entries and can own a particular bucket only once.
    bins = history[:, :-1] * 1000003
    bins ^= history[:, 1:] * 104729
    bins &= (1 << 20) - 1
    order = dict.fromkeys(bins[source, start : start + length - 1].tolist())
    owners = {bucket: set((np.flatnonzero(bins == bucket) // 15).tolist()) for bucket in order}
    selected = min(order, key=lambda bucket: len(owners[bucket]))
    witnesses = owners[selected]
    minimum = len(witnesses)

    # Count both reads even if the earlier page contains a complete copy.
    others = []
    if minimum == 2 or (minimum == 3 and source == min(witnesses)):
        others = [tuple(history[i].tolist()) for i in sorted(witnesses - {source})]
    copies = [any(page[i : i + length] == run for i in range(17 - length)) for page in others]
    absent = not any(copies)
    return dict(
        one=minimum <= 2 and absent,
        two=minimum == 1 or (len(others) > 0 and absent),
        pairs=pairs,
        buckets=len(order),
        minimum=minimum,
        selected=selected,
        posting_rows=int(minimum in (2, 3)),
        raw_one=int(minimum == 2),
        raw_two=len(others),
        exact=_unique(history, source, run),
    )
