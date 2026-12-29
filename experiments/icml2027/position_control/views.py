"""Only the already retrieved ID pages enter the intervention."""

import numpy as np

VOCAB = 248070


def need(ok, why):
    if not ok:
        raise ValueError(why)


def validate(query, pages, positions):
    b = len(query)
    need(
        all(type(x) is np.ndarray and x.dtype == np.int64 for x in (query, pages, positions))
        and b > 0
        and query.shape == (b, 16)
        and pages.shape == (b, 2, 16)
        and positions.shape == (b, 2)
        and (positions[:, 0] >= 0).all()
        and (positions[:, 1] >= -1).all()
        and (positions[:, 0] != positions[:, 1]).all()
        and ((0 <= query) & (query < VOCAB)).all()
        and np.where(positions[:, :, None] < 0, pages == -1, (pages >= 0) & (pages < VOCAB)).all(),
        "invalid retrieved pair",
    )


def relabel(ids):
    return np.where(ids < 0, ids, VOCAB - 1 - ids)


def overlaps(q, pages):
    return (
        pages[..., None] == q[:, None, None, :],
        pages[:, 0, :, None] == pages[:, 1, None, :],
    )


def batches(items):
    """Produce four joint moves, a bijective ID control and a [B,2] suffix boundary."""
    query, pages, positions = (np.stack(z) for z in zip(*items, strict=True))
    validate(query, pages, positions)
    lookup, cross = overlaps(query, pages)
    shared = lookup.any(-1) | np.stack([cross.any(-1), cross.any(-2)], axis=1)
    loc = np.arange(16)[None, None, :]
    begin = np.where(shared | (pages < 0), loc + 1, 0).max(axis=2, keepdims=True)
    views = []
    for k in range(4):
        source = np.where(loc < begin, loc, begin + (loc - begin - k) % np.maximum(16 - begin, 1))
        result = np.take_along_axis(pages, source, axis=2)
        views.append((query, result))
    views.append((relabel(query), relabel(pages)))
    need(np.array_equal(views[0][1], pages), "identity view")
    result = []
    for q, data in views:
        after, pair = overlaps(q, data)
        need(
            np.array_equal(lookup, after) and np.array_equal(cross, pair),
            "cross-page equality changed",
        )
        result.append(list(zip(q, data, positions, strict=True)))
    return result, begin[:, :, 0]


def eligible(query, rotated, truth, both, start):
    """After scoring, find the unique first ID and the room remaining for its reply."""
    from .witness import classify

    pages = rotated[0]
    hit = np.argwhere(pages == truth[0])
    expected = 0
    if len(hit) == 1:
        row, index = map(int, hit[0])
        width = int(np.sum(truth >= 0))
        if (
            (row == 0 or both)
            and index >= start[row]
            and np.array_equal(pages[row, index : index + width], truth[:width])
        ):
            room = 16 - (index + width)
            expected = 4 if room >= 3 else (2 if room >= 1 else 0)
    actual = classify(query.tolist(), [x.tolist() for x in rotated], truth.tolist(), both)
    need(actual == expected, "different witness classification")
    return actual
