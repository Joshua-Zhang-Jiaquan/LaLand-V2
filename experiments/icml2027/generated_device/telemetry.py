"""Memory and elapsed observations for one update of a disposable eight-rank smoke.

Call after the synchronized step and before copying any tensors for comparison.
The caller resets allocator peaks before each update and preserves the eight raw
rows. This module grants no admission, rate estimate or training credit.
"""

import math

__all__ = ["read_board", "summarize"]
_STATS = {
    "allocated": "allocated_bytes.all.peak",
    "active": "active_bytes.all.peak",
    "reserved": "reserved_bytes.all.peak",
    "current": "reserved_bytes.all.current",
}
_FIELDS = set(_STATS) | {"rank", "free", "total", "used", "busy", "seconds"}


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _memory(row):
    # state_measure is pure arithmetic. Importing state_observe.timing directly
    # would initialize its package and require PyTorch even for offline review.
    from state_measure import LIVE_FLOOR, TRAINABLE, _memory as validate

    free, total, used = row["free"], row["total"], row["used"]
    busy = row["busy"]
    _check(
        type(total) is type(free) is type(used) is int
        and 0 < total < 2**63
        and 0 <= free <= total
        and used == total - free
        and (busy is None or (type(busy) is float and 0 <= busy <= 1)),
        "inconsistent board reading",
    )
    memory = {key: row[key] for key in (*_STATS, "used", "busy")}
    reading = validate({"memory": memory}, total)
    # The clipped gradient is already in LIVE_FLOOR. Capture also retains
    # two FP32 clones and both 131K teacher outputs (at least BF16).
    captured = 2 * (4 * TRAINABLE + 131072 * 640 * 2)
    _check(
        min(memory["allocated"], memory["current"]) >= LIVE_FLOOR + captured,
        "reported memory cannot contain both captured rows",
    )
    return reading


def read_board(device, *, cuda=None):
    """Read allocator peaks and end-use bytes on the selected rank. Busy is optional."""
    rank = getattr(device, "index", None)
    _check(
        getattr(device, "type", None) == "cuda" and type(rank) is int and 0 <= rank < 8,
        "expected an indexed CUDA device",
    )
    if cuda is None:
        from torch import cuda

    current = cuda.current_device()
    _check(type(current) is int and current == rank, "different active device")
    capacity = cuda.get_device_properties(device).total_memory
    free, total = cuda.mem_get_info(device)
    stats = cuda.memory_stats(device)
    _check(
        type(capacity) is type(total) is type(free) is int and total == capacity,
        "unexpected board capacity",
    )
    _check(
        isinstance(stats, dict) and all(k in stats for k in _STATS.values()),
        "missing allocator statistics",
    )
    try:
        percent = cuda.utilization(device)
    except Exception:
        # Missing optional NVML support cannot replace or suppress allocator evidence.
        percent = None
    _check(
        percent is None or (type(percent) in (int, float) and 0 <= percent <= 100),
        "invalid utilization percentage",
    )
    row = dict(
        rank=rank,
        free=free,
        total=total,
        used=total - free,
        busy=None if percent is None else percent / 100,
        **{key: stats[field] for key, field in _STATS.items()},
    )
    _memory(row)
    return row


def _duration(x):
    return type(x) is float and math.isfinite(x) and x > 0


def summarize(rows, elapsed: float):
    """Check a single rank-ordered update. The pass flag is solely a memory check."""
    from state_measure import _peaks

    _check(
        type(rows) is list and len(rows) == 8 and _duration(elapsed), "invalid update"
    )
    readings = []
    for rank, row in enumerate(rows):
        _check(
            type(row) is dict
            and row.keys() == _FIELDS
            and type(row["rank"]) is int
            and row["rank"] == rank
            and _duration(row["seconds"]),
            "incomplete, misplaced or mistimed rank",
        )
        readings.append(_memory(row))
    _check(elapsed == max(row["seconds"] for row in rows), "incorrect rank MAX")
    # Evaluate both inequalities per device in bytes, including at exact equality.
    reserved_ok = all(r["reserved"] * 1000 <= 947 * r["total"] for r in rows)
    board_ok = all(
        sample[4] * 1000 < 968 * row["total"]
        for row, sample in zip(rows, readings, strict=True)
    )
    return dict(
        **_peaks(readings),
        max_current_reserved_bytes=max(r["current"] for r in rows),
        minimum_free_bytes=min(r["free"] for r in rows),
        minimum_total_bytes=min(r["total"] for r in rows),
        maximum_total_bytes=max(r["total"] for r in rows),
        seconds=elapsed,
        reserved_ok=reserved_ok,
        board_ok=board_ok,
        passed=reserved_ok and board_ok,
    )
