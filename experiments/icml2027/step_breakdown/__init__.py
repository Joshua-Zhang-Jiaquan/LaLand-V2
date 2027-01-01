"""Offline D2 warmup attribution from disjoint default-stream event intervals."""

from math import fsum, isfinite

from sustained_rate.phases import _linked
from .visits import Visit

__all__ = ["Visit", "verify_rank", "summarize"]
FIRST, LAST, WORLD, SEGMENTS = 9, 16, 8, 32
WIDTH, TILE, LABELS, VOCAB = 131072, 256, 64, 248070
PARTS = ("prepare", "decoder_alignment", "vocabulary_ce", "pointer_loss")
SLOTS = ("no_sync", "sync")


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _vector(values, size):
    _check(type(values) is list and len(values) == size, "unexpected vector size")


def _time(value):
    _check(type(value) is float and isfinite(value) and 0 <= value <= 7200,
           "invalid elapsed seconds")


def _children(visits, parent, replay, *, segments=SEGMENTS):
    """Split sequential ranges. No host- or rank-clock subtraction inside a span."""
    _vector(visits, segments)
    seen = set()
    pieces = {name: [] for name in PARTS}
    gaps, end = [], 0.
    for i, entry in enumerate(visits):
        _vector(entry, 7)
        index, *times = entry
        _check(type(index) is int and 0 <= index < segments and index not in seen
               and (replay or i == index), "duplicate, missing or out-of-order segment")
        seen.add(index)
        for v in times:
            _time(v)
        p, q, a, b, x, y = times
        _check(end <= p <= q <= a <= b <= x <= y, "overlap or reversed marker")
        gaps.extend((p - end, a - q))
        end = y
        for name, value in zip(PARTS, (q - p, b - a, x - b, y - x), strict=True):
            pieces[name].append(value)
    # CUDA reports elapsed milliseconds in single precision. Permit a small
    # endpoint discrepancy only. Never permit one observed interval over another.
    tolerance = max(2e-6, parent * 2**-20)
    _check(end <= parent + tolerance, "child outlasts parent")
    gaps.append(max(0., parent - end))
    totals = {key: fsum(values) for key, values in pieces.items()}
    _check(all(v > 0 for v in totals.values()), "missing method or gap")
    totals["remainder"] = fsum(gaps)
    error = fsum(totals.values()) - parent
    _check(abs(error) <= tolerance, "inconsistent parent total")
    return totals, error


def _expected(linked):
    active = 1 if linked else WIDTH // TILE
    empty = SEGMENTS - 1 if linked else 0
    return [active + empty, active + empty, empty, empty, active]


def _rank(count, rank, seconds, sections, breakdown):
    _check(type(count) is int and FIRST <= count <= LAST and type(rank) is int
           and 0 <= rank < WORLD, "wrong count or rank")
    _time(seconds)
    _vector(sections, 10)
    _vector(breakdown, 2)
    for value in sections:
        _time(value)
    _check(seconds > 0 and all(sections[k] > 0 for k in (1, 2, 3, 5, 6, 7))
           and fsum(sections) <= seconds + max(.01, seconds * .01), "invalid section totals")
    rows = []
    for slot, record in enumerate(breakdown):
        _check(type(record) is dict and record.keys() == {"linked", "forward", "replay", "ce"},
               "unexpected row fields")
        linked = _linked(count, rank, slot)
        _check(record["linked"] is linked, "incorrect generated row kind")
        calls = record["ce"]
        _vector(calls, 5)
        _check(all(type(x) is int for x in calls) and calls == _expected(linked),
               "incorrect CE or gradient counts")
        inputs, targets, forward, backward = sections[4 * slot:4 * slot + 4]
        measured = dict(inputs=inputs, teacher_targets=targets)
        errors = []
        for phase, duration in (("forward", forward), ("replay", backward)):
            times, error = _children(record[phase], duration, phase == "replay")
            for key, value in times.items():
                prefix = "backward" if phase == "replay" and key == "remainder" else phase
                measured[f"{prefix}_{key}"] = value
            errors.append(abs(error))
        rows.append((linked, measured, max(errors)))
    total = {k: fsum(row[1][k] for row in rows) for k in rows[0][1]}
    total.update(clip=sections[8], optimizer=sections[9])
    return seconds, rows, total, fsum(sections)


def verify_rank(count, rank, seconds, sections, breakdown):
    """Validate one full rank-update before peer collection. Raise ValueError on failure."""
    _rank(count, rank, seconds, sections, breakdown)
    return True


def _mean(rows):
    if not rows:
        return dict(observations=0)
    return dict(observations=len(rows), mean_ms={
        k: fsum(row[k] for row in rows) * 1000 / len(rows) for k in rows[0]
    })


def _aggregate(group):
    wall, events = (fsum(rec[k] for rec in group) for k in (0, 3))
    by_slot = {}
    for slot, name in enumerate(SLOTS):
        rows = [r[1][slot] for r in group]
        by_slot[name] = {
            role: _mean([values for linked, values, _ in rows if linked is want])
            for role, want in (("plain", False), ("linked", True))
        }
    return dict(**_mean([r[2] for r in group]), by_slot=by_slot,
                rank_seconds=wall, event_seconds=events, wall_minus_events=wall - events,
                max_abs_closure_seconds=max(e for r in group for _, _, e in r[1]))


def _work(group):
    """Geometry over validated visits, independent of event time."""
    n = 2 * len(group)
    linked = sum(row[0] for r in group for row in r[1])
    plain = n - linked
    targets = plain * WIDTH + linked * LABELS
    visits = n * SEGMENTS
    table = plain * (WIDTH // TILE) + linked
    empty = linked * (SEGMENTS - 1)
    return dict(plain_rows=plain, linked_rows=linked, physical_positions=n * WIDTH,
                supervised_targets=targets, segments_each_direction=visits,
                child_events=12 * visits, decoder_layer_calls_each_direction=28 * visits,
                ce_calls_each_direction=table + empty, empty_calls_each_direction=empty,
                active_table_derivatives=table, logical_logits_each_direction=targets * VOCAB)


def summarize(updates):
    """Accept counts 9..16 only. Return case-free aggregates after complete validation."""
    _vector(updates, LAST - FIRST + 1)
    records, slowest = [], []
    for count, item in enumerate(updates, FIRST):
        _check(type(item) is dict and {"count", "workers", "sections", "breakdown"} <= item.keys()
               and type(item["count"]) is int and item["count"] == count, "wrong update")
        for key in ("workers", "sections", "breakdown"):
            _vector(item[key], WORLD)
        group = []
        for rank, worker in enumerate(item["workers"]):
            _check(type(worker) is dict and type(worker.get("rank")) is int
                   and worker["rank"] == rank, "missing or reordered worker")
            group.append(_rank(count, rank, worker.get("seconds"),
                               item["sections"][rank], item["breakdown"][rank]))
        maximum = max(group, key=lambda r: r[0])
        if "seconds" in item:
            _time(item["seconds"])
            _check(item["seconds"] == maximum[0], "incorrect slowest rank")
        records.extend(group)
        slowest.append(maximum)
    return dict(version="step-breakdown-v1", first=FIRST, last=LAST,
                updates=len(updates), world=WORLD, work=_work(records),
                all=_aggregate(records), slowest=_aggregate(slowest))
