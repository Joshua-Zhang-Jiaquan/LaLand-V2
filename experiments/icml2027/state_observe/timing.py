"""End-of-update memory and clock readings. No device setup or allocation."""

import time

import state_measure as m
from vocab_qualify.protocol import check


def memory(stats, *, free, total, capacity, busy_percent=None):
    """Use reset allocator peaks and the simultaneous device memory reading."""
    check(
        type(total) is type(free) is type(capacity) is int
        and total == capacity
        and 0 <= free <= total
        and (busy_percent is None or (m._number(busy_percent) and 0 <= busy_percent <= 100)),
        "invalid memory or utilization sample",
    )

    def value(field):
        check(field in stats, "missing allocator reading")
        return stats[field]

    data = dict(
        allocated=value("allocated_bytes.all.peak"),
        active=value("active_bytes.all.peak"),
        reserved=value("reserved_bytes.all.peak"),
        current=value("reserved_bytes.all.current"),
        used=total - free,
        busy=None if busy_percent is None else busy_percent / 100,
    )
    m._memory(dict(memory=data), total)
    return data


class Clock:
    """One local worker lifetime. No rank may start its next timer before recording the last."""

    def __init__(self, *, monotonic_ns=time.monotonic_ns, unix_ns=time.time_ns):
        self.now = monotonic_ns
        self.wall = unix_ns
        self.start_ns = self.wall()
        self.origin = self.last = self.now()
        check(
            type(self.start_ns) is type(self.origin) is int
            and 0 < self.start_ns < 2**63
            and self.origin >= 0,
            "bad start time",
        )
        self.phase = "idle"
        self.previous = 0

    def _tick(self):
        now = self.now()
        check(type(now) is int and self.last <= now, "clock moved backwards")
        self.last = now
        return now

    def begin(self, reset):
        """Call immediately after synchronization and the rank barrier."""
        check(self.phase == "idle", "already timing or not marked")
        reset()
        self.start = self._tick()
        self.phase = "running"

    def stop(self, synchronize):
        """Call immediately after the optimizer step."""
        check(self.phase == "running", "no update in progress")
        synchronize()
        dt = self._tick() - self.start
        check(dt > 0, "nonpositive interval")
        self.seconds = dt / 1e9
        self.phase = "stopped"
        return self.seconds

    def mark(self, slowest):
        """After the MAX reduction, before full-state reads. Use rank zero for elapsed_ns."""
        check(
            self.phase == "stopped" and m._number(slowest) and slowest >= self.seconds,
            "invalid rank maximum",
        )
        elapsed = self._tick() - self.origin
        check(
            elapsed - self.previous + 1 >= slowest * 1e9 and elapsed > self.previous,
            "insufficient trainer time",
        )
        self.previous = elapsed
        self.phase = "idle"
        return elapsed

    def finish(self):
        check(self.phase == "idle" and self.previous > 0, "incomplete timing")
        duration = self._tick() - self.origin
        end = self.wall()
        check(
            type(end) is int
            and self.start_ns < end < 2**63
            and duration < 2**63
            and abs(end - self.start_ns - duration) < 2 * 10**9,
            "worker clock drift",
        )
        self.phase = "finished"
        return dict(start_ns=self.start_ns, end_ns=end, duration_ns=duration)
