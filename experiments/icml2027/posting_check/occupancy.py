"""Exact single-page event counts and high precision finite-horizon probabilities."""

from decimal import Decimal, localcontext
from math import isclose

from . import alternate

BUCKETS = 1 << 20
LENGTHS = (4096, 16384, 65536, 131072, 262144, 524288)
TARGETS = (4, 7, 11)


def _page(active, buckets, draws):
    """Count the ways to go from i to j distinct touched buckets without a second page.

    The j-i buckets first touched on this page can each occur again here.
    The i touched on earlier pages are forbidden. Each path still counts all
    ordered draw outcomes, including repeated occurrences of unrelated buckets.
    """
    rows = []
    for i in range(active + 1):
        counts = [0] * (active + 1)
        counts[i] = 1
        for _ in range(draws):
            nxt = [0] * (active + 1)
            for j in range(i, active + 1):
                nxt[j] += counts[j] * (buckets - active + j - i)
                if j < active:
                    nxt[j + 1] += counts[j] * (active - j)
            counts = nxt
        rows.append(counts)
    return rows


def _apply(pages, counts, total):
    """Apply a substochastic transition by squaring. Missing mass is overflow."""
    n = len(counts)

    def move(vector, matrix):
        return [sum((vector[i] * matrix[i][j] for i in range(j + 1)), Decimal(0)) for j in range(n)]

    vector = [Decimal(1)] + [Decimal(0)] * (n - 1)
    matrix = [[Decimal(x) / total for x in row] for row in counts]
    while pages:
        if pages % 2:
            vector = move(vector, matrix)
        pages //= 2
        if pages:
            matrix = [move(row, matrix) for row in matrix]
    return vector


def probabilities(pages, targets, buckets=BUCKETS, draws=15):
    if not (
        all(type(v) is int for v in (pages, targets, buckets, draws))
        and pages >= 0
        and buckets >= 1
        and draws >= 1
        and 0 <= targets <= buckets
    ):
        raise ValueError("invalid occupancy dimensions")
    with localcontext() as ctx:
        ctx.prec = 72
        steps = pages * draws
        values = _apply(pages, _page(targets, buckets, draws), buckets**draws)
        event = _apply(steps, _page(targets, buckets, 1), buckets)
        zero = (Decimal(buckets - targets) / buckets) ** steps if steps else Decimal(1)
        if max(abs(zero - values[0]), abs(zero - event[0])) > Decimal("1e-55"):
            raise ArithmeticError("closed form disagreement")
        answer = tuple(map(float, (values[0], sum(values), sum(event))))
        if not (0 <= answer[0] <= answer[2] <= answer[1] <= 1):
            raise ArithmeticError("non-nested sensitivity")
        return answer


def report():
    rows = []
    for length in LENGTHS:
        pages = length // 16 - 2
        for k in TARGETS:
            current = probabilities(pages, k)
            other = alternate.probabilities(pages, k)
            if not all(
                isclose(x, y, abs_tol=1e-14, rel_tol=5e-14)
                for x, y in zip(current, other, strict=True)
            ):
                raise ArithmeticError("independent occupancy calculation disagrees")
            old, bounded, low = current
            rows.append(
                dict(
                    length=length,
                    unrelated_pages=pages,
                    distinct_buckets=k,
                    original=old,
                    bounded=bounded,
                    event_lower_bound=low,
                    gain=bounded - old,
                )
            )
    primary = next(r["gain"] for r in rows if r["length"] == 524288 and r["distinct_buckets"] == 7)
    return dict(buckets=BUCKETS, draws=15, primary_gain=primary, rows=rows)
