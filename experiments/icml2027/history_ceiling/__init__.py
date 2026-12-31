"""Bounds on the number of targets with continuous history."""

from collections import Counter

WIDTH = 524288
HISTORY = WIDTH // 2


def demand(condition):
    if not condition:
        raise ValueError("invalid history allocation")


def marginal(length, width, history, unit, one):
    """Yield nonincreasing gains. Segment histories cannot cross a row."""
    demand(
        all(type(v) is int for v in (length, width, history, unit))
        and length >= 0
        and width > 0
        and 2 * history >= width
        and 0 < unit <= width - history
        and type(one) is bool
    )
    cap = (width - history) // unit
    full, rest = divmod(length, history + unit * cap)
    if full and one:
        return (cap,)
    extra = max(0, (rest - history) // unit)
    return (cap,) * full + ((extra,) if extra else ())


def bound(counts, slots, width, history, unit, one):
    demand(type(slots) is int and slots >= 0)
    marginal(0, width, history, unit, one)
    gains = Counter()
    eligible = 0
    for length, n in counts.items():
        demand(type(n) is int and n > 0)
        parts = marginal(length, width, history, unit, one)
        if parts:
            eligible += n
        for value in parts:
            gains[value] += n
    used = total = 0
    for value in sorted(gains, reverse=True):
        take = min(slots - used, gains[value])
        total += take * value
        used += take
    return dict(units=total, segments=used, eligible_records=eligible)


def shortages(targets, slots, history):
    demand(
        type(targets) is int
        and type(slots) is int
        and slots > 0
        and type(history) is int
        and WIDTH // 2 <= history < WIDTH
        and 0 <= targets <= slots * (WIDTH - history)
    )
    cap = WIDTH - history
    result = {}
    for percent in (1, 5, 10):
        need = (slots * WIDTH * percent + 99) // 100
        missing = max(0, need - targets)
        result[str(percent)] = dict(
            targets=need,
            shortfall=missing,
            extra_full_width_records_at_least=(missing + cap - 1) // cap,
        )
    return result


def ceilings(domains, seats, history):
    demand(set(domains) == set(seats) and seats)
    result = {}
    for label, one in (("disjoint", False), ("once", True)):
        values = {}
        for unit in (1, 256):
            per = {
                k: bound(v, seats[k], WIDTH, history, unit, one)
                for k, v in domains.items()
            }
            total = {
                k: sum(v[k] for v in per.values()) for k in next(iter(per.values()))
            }
            values[str(unit)] = dict(total=total, by_domain=per)
        demand(values["256"]["total"]["units"] * 256 <= values["1"]["total"]["units"])
        result[label] = values
    for k in ("1", "256"):
        demand(
            result["disjoint"][k]["total"]["units"]
            >= result["once"][k]["total"]["units"]
        )
    return result
