"""Two rates on a fixed 120-update generated D2 trace. Pure arithmetic only."""

from math import comb, isfinite, ulp

_WIDTH, _BATCH, _RANKS = 131072, 16, 8
_WARMUP, _BLOCK, _COUNT = 20, 10, 10
_STEPS = _WARMUP + _BLOCK * _COUNT
_WORK = _WIDTH * _BATCH * _BLOCK


def _ratio(numerator, denominator):
    try:
        result = numerator / denominator
    except OverflowError as exc:
        raise ValueError("unrepresentable clock or rate") from exc
    if not isfinite(result) or result <= 0:
        raise ValueError("unrepresentable clock or rate")
    return result


def _interval(blocks, numerator):
    """Exact inverse-CDF endpoints for fixed work divided by resampled ticks.

    A count vector describes a multiset of n draws from n observed blocks.
    At each level choose which of the remaining draw slots receive this block.
    The number of represented sequences is the product of the binomials.
    """
    n = len(blocks)
    mass = {}
    vectors = 0

    def visit(i, left, duration, multiplicity):
        nonlocal vectors
        if i == n - 1 or left == 0:
            duration += left * blocks[i]
            mass[duration] = mass.get(duration, 0) + multiplicity
            vectors += 1
            return
        for count in range(left + 1):
            visit(i + 1, left - count, duration + count * blocks[i],
                  multiplicity * comb(left, count))

    visit(0, n, 0, 1)
    paths = n ** n
    if vectors != comb(2 * n - 1, n - 1) or sum(mass.values()) != paths:
        raise ArithmeticError("incomplete bootstrap support")

    # Descending duration means ascending throughput. Keep equal times together.
    bounds = []
    cumulative = 0
    for ticks in sorted(mass, reverse=True):
        cumulative += mass[ticks]
        while len(bounds) < 2 and 40 * cumulative >= (1, 39)[len(bounds)] * paths:
            bounds.append(_ratio(numerator, ticks))
        if len(bounds) == 2:
            return bounds
    raise ArithmeticError("unreachable percentile")


def _hours(ticks, scale):
    return _ratio(_RANKS * ticks, 3600 * scale)


def _window(blocks, scale):
    elapsed = sum(blocks)
    numerator = _WORK * _COUNT * scale
    rate = _ratio(numerator, elapsed)
    slow = _ratio(_WORK * scale, max(blocks))
    fast = _ratio(_WORK * scale, min(blocks))
    lo, hi = _interval(blocks, numerator)
    if not (slow <= rate <= fast and slow <= lo <= hi <= fast):
        raise ArithmeticError("rates outside block support")
    return dict(
        seconds=_ratio(elapsed, scale), h100_hours=_hours(elapsed, scale),
        positions_per_second=rate,
        block_seconds=[_ratio(t, scale) for t in blocks],
        first_40_positions_per_second=_ratio(_WORK * 4 * scale, sum(blocks[:4])),
        last_40_positions_per_second=_ratio(_WORK * 4 * scale, sum(blocks[-4:])),
        min_block_positions_per_second=slow, max_block_positions_per_second=fast,
        ci95=[lo, hi],
    )


def summarize(seconds, wall_seconds):
    """Summarize one trace of eight-rank maxima and cumulative worker marks.

    Both arguments are lists of 120 positive finite Python floats in seconds.
    Entry i is update i+1. Worker marks begin from a common zero before step 1.
    Only updates 21 through 120 enter either throughput estimate.
    """
    for series in (seconds, wall_seconds):
        if (type(series) is not list or len(series) != _STEPS or
                any(type(x) is not float or not isfinite(x) or x <= 0 for x in series)):
            raise ValueError("expected 120 positive finite float seconds on each clock")
    # All binary64 inputs share a power-of-two tick scale. Integer differences,
    # block sums and resampling totals avoid intermediate rounding and false ties.
    values = [v.as_integer_ratio() for v in seconds + wall_seconds]
    scale = max(d for _, d in values)
    ticks = [n * (scale // d) for n, d in values]
    updates, marks = ticks[:_STEPS], [0, *ticks[_STEPS:]]
    for i, duration in enumerate(updates):
        elapsed = marks[i + 1] - marks[i]
        tolerance = 1e-9 + 4 * ulp(wall_seconds[i])
        a, b = tolerance.as_integer_ratio()
        if elapsed <= 0 or (duration - elapsed) * b > a * scale:
            raise ValueError(f"worker clock does not enclose update {i + 1}")

    starts = range(_WARMUP, _STEPS, _BLOCK)
    sync = [sum(updates[i:i + _BLOCK]) for i in starts]
    wall = [marks[i + _BLOCK] - marks[i] for i in starts]
    if sum(sync) != sum(updates[_WARMUP:]) or sum(wall) != marks[-1] - marks[_WARMUP]:
        raise ArithmeticError("window coverage mismatch")
    return dict(
        width=_WIDTH, batch=_BATCH, ranks=_RANKS, positions_per_update=_WIDTH * _BATCH,
        warmup=_WARMUP, first=_WARMUP + 1, last=_STEPS, measured=_STEPS - _WARMUP,
        positions=_WORK * _COUNT, worker_seconds=wall_seconds[-1],
        worker_h100_hours=_hours(marks[-1], scale),
        all_update_seconds=_ratio(sum(updates), scale),
        all_update_h100_hours=_hours(sum(updates), scale),
        bootstrap=dict(blocks=_COUNT, updates_per_block=_BLOCK,
                       vectors=comb(2 * _COUNT - 1, _COUNT - 1), resamplings=_COUNT ** _COUNT),
        synchronized=_window(sync, scale), wall=_window(wall, scale),
    )
