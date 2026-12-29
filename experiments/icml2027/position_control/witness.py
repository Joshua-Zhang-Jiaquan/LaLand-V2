"""Scalar verification of paired page rotations, independent of predictions.

Keep page positions, retained support and the first destination's nonnegative
address weights fixed. The cross-equality matrices preserve the reader's
alignment inputs. The caller must check the position and weight commitments.

If the unique first target lands at address j, its pooled score is exactly w_j.
Every other possible landing i now contains a different ID with pooled score
at least w_i. A unique winning target therefore requires w_j > w_i for every
such i. Two different nonwrapping shifts cannot both satisfy this inequality.
Abstaining on ties or falling back can only remove wins. At most one of the
certified views can recover the whole reply, since that requires its first ID.
"""

_PAGE = 16
_VOCAB = 248070


def _shape(row, length):
    if type(row) is not list or len(row) != length:
        raise ValueError("wrong witness shape")


def _ids(row, *, missing=False):
    _shape(row, _PAGE)
    if missing and all(type(x) is int and x == -1 for x in row):
        return
    if any(type(x) is not int or not 0 <= x < _VOCAB for x in row):
        raise ValueError("invalid raw ID or partially missing page")


def _answer(truth):
    _shape(truth, 4)
    if any(type(x) is not int or (x != -2 and not 0 <= x < _VOCAB) for x in truth):
        raise ValueError("invalid answer ID")
    answer = [x for x in truth if x != -2]
    if not answer or truth != answer + [-2] * (4 - len(answer)):
        raise ValueError("expected a nonempty reply with trailing padding")
    return answer


def _start(page, query, other):
    blocked = set(query) | set(other) | {-1}
    return 1 + max((i for i, x in enumerate(page) if x in blocked), default=-1)


def _columns(page):
    """Bit i denotes a match at column i, retaining every duplicate position."""
    masks = {}
    for i, x in enumerate(page):
        if x >= 0:
            masks[x] = masks.get(x, 0) | (1 << i)
    return masks


def _equalities(query, pair):
    first, second = map(_columns, pair)
    return (
        tuple(first.get(x, 0) for x in query),
        tuple(second.get(x, 0) for x in query),
        tuple(second.get(x, 0) for x in pair[0]),
    )


def classify(query, pairs, truth, use_both):
    """Return the largest certified cohort size in {0, 2, 4}, independently of accuracy."""
    if type(use_both) is not bool:
        raise ValueError("expected a boolean support choice")
    _ids(query)
    answer = _answer(truth)
    _shape(pairs, 4)
    for pair in pairs:
        _shape(pair, 2)
        for page in pair:
            _ids(page, missing=True)

    original = pairs[0]
    starts = [_start(page, query, original[1 - j]) for j, page in enumerate(original)]
    matrices = _equalities(query, original)
    for k, pair in enumerate(pairs):
        for j, page in enumerate(original):
            start = starts[j]
            for i, token in enumerate(page):
                dest = i if i < start else start + (i - start + k) % (_PAGE - start)
                if pair[j][dest] != token:
                    raise ValueError("incorrect suffix rotation")
        if _equalities(query, pair) != matrices:
            raise ValueError("changed cross-equality matrix")

    hits = [(j, i) for j, page in enumerate(original) for i, x in enumerate(page) if x == answer[0]]
    if len(hits) != 1:
        return 0
    page, pos = hits[0]
    if (page == 1 and not use_both) or pos < starts[page]:
        return 0
    for k, pair in enumerate(pairs):
        left = pos + k
        right = left + len(answer)
        if right > _PAGE or pair[page][left:right] != answer:
            return 2 if k >= 2 else 0
    return 4
