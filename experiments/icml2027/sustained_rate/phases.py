"""Default-stream warmup event accounting for generated D2 updates 9 through 16.

Mean milliseconds are per rank-update. Shares use all ten observed intervals
in the selected subset, rank_share uses the corresponding rank wall seconds.
The signed margin is wall minus events. Elapsed intervals and margins do not
identify utilization, overlap on other streams or causes of delay.
"""

from math import fsum, isfinite

_PHASES = ("input_setup", "targets", "forward", "backward")
_FIRST, _LAST, _WORLD = 9, 16, 8


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _linked(count, rank, slot):
    # Generated.step = 10883 + count - 1. Generated._linked uses four
    # rotating global indices (two in each serial slot).
    shift = count - 1
    return any(rank == (shift + 2 * j) % 8 for j in (2 * slot, 2 * slot + 1))


def _records(updates):
    _need(type(updates) is list and len(updates) == 120, "expected 120 updates")
    for count, item in enumerate(updates, 1):
        _need(type(item) is dict and type(item.get("count")) is int and item["count"] == count,
              "wrong update order")
        workers = item.get("workers")
        _need(type(workers) is list and len(workers) == _WORLD, "expected eight ranks")
        sampled = _FIRST <= count <= _LAST
        events = item.get("sections")
        _need("sections" in item and (
            (type(events) is list and len(events) == _WORLD) if sampled else events is None
        ), "unexpected event coverage")
        group = []
        for rank, w in enumerate(workers):
            _need(type(w) is dict and type(w.get("rank")) is int and w["rank"] == rank,
                  "wrong rank order")
            elapsed = w.get("seconds")
            _need(type(elapsed) is float and isfinite(elapsed) and elapsed > 0,
                  "invalid rank clock")
            if sampled:
                x = events[rank]
                _need(type(x) is list and len(x) == 10
                      and all(type(v) is float and isfinite(v) and v >= 0 for v in x)
                      and all(x[i] > 0 for i in (1, 2, 3, 5, 6, 7)),
                      "invalid row event intervals")
                _need(fsum(x) <= elapsed + max(.01, .01 * elapsed), "events exceed rank clock")
                group.append((count, rank, elapsed, x))
        if sampled:
            yield group


def _clocks(group):
    return fsum(r[2] for r in group), fsum(t for r in group for t in r[3])


def _measure(group, indices, clocks):
    wall, events = clocks
    seconds = fsum(r[3][i] for r in group for i in indices)
    result = dict(mean_ms=seconds / len(group) * 1000, share=seconds / events,
                  rank_share=seconds / wall)
    _need(all(map(isfinite, result.values())), "unrepresentable event rate")
    return result


def _row(group, slot):
    result = dict(observations=len(group))
    if group:
        clocks = _clocks(group)
        start = 4 * slot
        for i, key in enumerate(_PHASES, start):
            result[key] = _measure(group, (i,), clocks)
        result["total"] = _measure(group, range(start, start + 4), clocks)
    return result


def _aggregate(group):
    clocks = _clocks(group)
    wall, events = clocks
    _need(isfinite(events / wall), "unrepresentable coverage")
    phases = {name: _measure(group, (i, i + 4), clocks) for i, name in enumerate(_PHASES)}
    phases["clip"] = _measure(group, (8,), clocks)
    phases["optimizer"] = _measure(group, (9,), clocks)
    rows = {}
    for slot, name in enumerate(("no_sync", "sync")):
        linked, ordinary = [], []
        for record in group:
            (linked if _linked(record[0], record[1], slot) else ordinary).append(record)
        rows[name] = dict(all=_row(group, slot), linked=_row(linked, slot),
                          ordinary=_row(ordinary, slot))
    return dict(observations=len(group), rank_seconds=wall, event_seconds=events,
                margin_seconds=wall - events, coverage=events / wall, phases=phases, rows=rows)


def _sensitivity(samples):
    """Fixed-other-times arithmetic on warmup only. No performance prediction."""
    scopes = {name: (j, j + 4) for j, name in enumerate(_PHASES)}
    scopes.update(clip=(8,), optimizer=(9,), student=(2, 3, 6, 7),
                  teacher_and_student=(1, 2, 3, 5, 6, 7))
    elapsed = [[r[2] for r in group] for group in samples]
    slowest = [max(range(_WORLD), key=times.__getitem__) for times in elapsed]
    baseline = fsum(map(max, elapsed))
    # For the sensitivity calculation only, reconcile a small event overrun
    # proportionally. Keep the measured clocks, events and margins unmodified.
    scaled = 0
    section_times = []
    for group in samples:
        rows = []
        for _, _, wall, x in group:
            events = fsum(x)
            scaled += events > wall
            factor = wall / events if events > wall else 1.
            rows.append([q * factor for q in x])
        section_times.append(rows)

    def shorten(indices, fraction):
        maxima, shifted = [], 0
        for prior, times, block in zip(slowest, elapsed, section_times, strict=True):
            after = [max(0., t - fraction * fsum(x[j] for j in indices))
                     for t, x in zip(times, block, strict=True)]
            changed = max(range(_WORLD), key=after.__getitem__)
            shifted += changed != prior
            maxima.append(after[changed])
        remaining = fsum(maxima)
        _need(0 <= remaining <= baseline, "invalid adjusted duration")
        return dict(seconds=remaining, saved_fraction=(baseline - remaining) / baseline,
                    slowest_rank_changes=shifted)

    return dict(seconds=baseline, adjusted_ranks=scaled,
                scenarios={k: dict(half=shorten(indices, .5), zero=shorten(indices, 1.))
                           for k, indices in scopes.items()})


def summarize(updates):
    """Report 64 rank-updates and the slowest rank per update, ties by smallest rank."""
    try:
        samples = list(_records(updates))
        all_ranks = [record for group in samples for record in group]
        # max returns the first equal item in validated ascending rank order.
        slowest = [max(group, key=lambda r: r[2]) for group in samples]
        return dict(first=_FIRST, last=_LAST, updates=len(samples), ranks=_WORLD,
                    all=_aggregate(all_ranks), slowest=_aggregate(slowest),
                    sensitivity=_sensitivity(samples))
    except OverflowError as exc:
        raise ValueError("unrepresentable duration sum") from exc
