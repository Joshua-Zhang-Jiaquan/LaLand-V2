"""Optional single-node lifetime and cost closure for two disposable student modes."""

from math import ceil
from os import getpid

import state_measure as m
import state_peaks
from vocab_qualify.protocol import check, pin

__all__ = ["start", "finish", "verify"]
_SCOPE = "state-lifetime-v1"
_CLOCKS = "start_ns origin_ns stop_ns end_ns"


def _natural(n):
    return type(n) is int and 0 < n < 2**63


def _list(items, n):
    check(type(items) is list and len(items) == n, "missing or repeated evidence")
    return items


def _opening(plan, slot, rank, pid, wall, origin):
    return dict(plan=m.digest(plan), slot=slot, rank=rank, pid=pid, start_ns=wall, origin_ns=origin)


def start(plan, *, plan_pin, slot, rank, clock):
    """Seal the returned private opening externally before initializing the worker."""
    check(
        plan_pin == m.digest(plan)
        and type(slot) is int
        and slot in (0, 1)
        and type(rank) is int
        and 0 <= rank < m.WORLD
        and clock.phase == "idle"
        and clock.previous == 0
        and clock.last == clock.origin,
        "incorrect plan, slot, rank or start",
    )
    return _opening(plan, slot, rank, getpid(), clock.start_ns, clock.origin)


def finish(opening, *, start_pin, clock, peak, audit):
    """Call after monitor.finish(). Rank zero adds result['clock'] to its receipt."""
    check(
        start_pin == m.digest(opening)
        and opening["pid"] == getpid()
        and opening["start_ns"] == clock.start_ns
        and opening["origin_ns"] == clock.origin
        and clock.previous == peak["phases"][-1]["elapsed_ns"]
        and peak["phases"][-1]["phase"] == "teardown",
        "different worker clock or unfinished teardown",
    )
    timing = clock.finish()
    return dict(
        opening=start_pin,
        clock=timing,
        stop_ns=clock.last,
        peak=m.digest(peak),
        audit=m.digest(audit),
    )


def _span(row, outer=None):
    """Unix readings surround a shared host monotonic interval."""
    start, origin, stop, end = (row[k] for k in _CLOCKS.split())
    check(
        all(map(_natural, (start, origin, stop, end)))
        and end > start
        and stop > origin
        and abs(end - start - (stop - origin)) < 2 * 10**9,
        "invalid lifetime clock",
    )
    if outer is not None:
        check(
            outer["start_ns"] <= start
            and end <= outer["end_ns"]
            and outer["origin_ns"] <= origin
            and stop <= outer["stop_ns"]
            and start + (stop - origin)
            <= max(outer["end_ns"], outer["start_ns"] + outer["stop_ns"] - outer["origin_ns"])
            and abs(start - outer["start_ns"] - (origin - outer["origin_ns"])) < 2 * 10**9,
            "worker outside supervisor coverage",
        )
    return stop - origin


def _boundaries(receipt, peaks, origins):
    # Each update begins after a barrier. All ranks mark only after MAX(seconds).
    # Use the latest preceding mark and the earliest following mark on the same host.
    left, previous = max(origins), 0
    for j, (_, count) in enumerate(state_peaks.PHASES):
        if not count:
            continue
        marks = [t + p["phases"][j]["elapsed_ns"] for t, p in zip(origins, peaks, strict=True)]
        rows = receipt["events"][previous:count]
        minimum = sum(ceil(row["seconds"] * 10**9) - 1 for row in rows)
        check(min(marks) - left >= minimum, "impossible synchronized update interval")
        left, previous = max(marks), count
    return left


def _slot(plan, i, receipt, peaks, starts, ends, window, pins, used):
    mode = plan["order"][i]
    m._fields(window, _CLOCKS + " mode exits")
    check(window["mode"] == mode, "different supervisor mode")
    origins, stops = [], []
    for r, process in enumerate(_list(window["exits"], m.WORLD)):
        opened, closed, part = starts[r], ends[r], peaks[r]
        a, b = pins["starts"][i][r], pins["ends"][i][r]
        pid, spawn, reap = process["pid"], process["spawn_ns"], process["reaped_ns"]
        check(
            _natural(pid)
            and pid not in used
            and m._same(
                process,
                dict(
                    rank=r,
                    pid=pid,
                    opening=a,
                    closing=b,
                    exit_code=0,
                    spawn_ns=spawn,
                    reaped_ns=reap,
                ),
            ),
            "missing fresh successful process",
        )
        used.add(pid)
        origin, wall = opened["origin_ns"], opened["start_ns"]
        check(
            m._same(opened, _opening(plan, i, r, pid, wall, origin))
            and a == m.digest(opened)
            and b == m.digest(closed),
            "unwitnessed rank clocks",
        )
        m._fields(closed, "opening peak audit clock stop_ns")
        check(
            closed["opening"] == a
            and closed["peak"] == m.digest(part)
            and closed["audit"] == pins["audits"][i],
            "wrong rank evidence",
        )
        clock = closed["clock"]
        m._fields(clock, "start_ns end_ns duration_ns")
        span = dict(
            start_ns=wall, origin_ns=origin, end_ns=clock["end_ns"], stop_ns=closed["stop_ns"]
        )
        dt = _span(span, window)
        check(
            _natural(spawn)
            and _natural(reap)
            and window["origin_ns"] <= spawn < origin
            and span["stop_ns"] < reap <= window["stop_ns"],
            "rank outside supervisor launch or exit bracket",
        )
        check(
            _natural(clock["duration_ns"])
            and _natural(clock["start_ns"])
            and clock["start_ns"] == wall
            and clock["duration_ns"] == dt
            and dt > part["phases"][-1]["elapsed_ns"]
            and (r != 0 or m._same(clock, {k: receipt[k] for k in clock})),
            "clock disagrees with teardown or writer receipt",
        )
        origins.append(origin)
        stops.append(span["stop_ns"])
    check(_boundaries(receipt, peaks, origins) < min(stops), "rank left before final update")
    return dict(
        supervisor_ns=window["stop_ns"] - window["origin_ns"],
        rank_span_ns=max(stops) - min(origins),
        writer_ns=stops[0] - origins[0],
        before_writer_ns=origins[0] - min(origins),
        after_writer_ns=max(stops) - stops[0],
    )


def _billing(plan, supervisor, charge, terminal_pin):
    m._fields(supervisor, _CLOCKS + " version plan allocation node windows")
    identity = plan["identity"]
    check(
        supervisor["version"] == _SCOPE
        and supervisor["plan"] == m.digest(plan)
        and supervisor["allocation"] == identity["allocation"]
        and supervisor["node"] == identity["devices"][0]["node"],
        "wrong supervisor",
    )
    duration = _span(supervisor)
    first, second = _list(supervisor["windows"], 2)
    a, b = _span(first, supervisor), _span(second, supervisor)
    check(
        first["stop_ns"] <= second["origin_ns"]
        and max(first["end_ns"], first["start_ns"] + a) <= second["start_ns"],
        "overlapping process groups",
    )
    m._fields(charge, "supervisor terminal charged_h100_ms")
    terminal = charge["terminal"]
    m._fields(terminal, "allocation raw status cards running_time_ms max_running_time_ms")
    check(terminal_pin == m.digest(terminal), "missing independent allocation close")
    ms = terminal["running_time_ms"]
    check(
        terminal["allocation"] == identity["allocation"]
        and charge["supervisor"] == m.digest(supervisor)
        and pin(terminal["raw"])
        and terminal["status"] == "job_succeeded"
        and _natural(terminal["cards"])
        and terminal["cards"] == m.WORLD
        and _natural(ms)
        and _natural(terminal["max_running_time_ms"])
        and _natural(charge["charged_h100_ms"])
        and ms <= terminal["max_running_time_ms"]
        and charge["charged_h100_ms"] == ms * m.WORLD
        and ms * 10**6 >= max(duration, supervisor["end_ns"] - supervisor["start_ns"]),
        "allocation or charge does not cover the pair exactly once",
    )
    return dict(
        charged_h100_hours=ms * m.WORLD / 3600000,
        billed_ns=ms * 10**6,
        outside_supervisor_ns=ms * 10**6 - duration,
        before_ns=first["origin_ns"] - supervisor["origin_ns"],
        between_ns=second["origin_ns"] - first["stop_ns"],
        after_ns=supervisor["stop_ns"] - second["stop_ns"],
        paired_supervisor_ns=a + b,
    )


def _receipts(plan, first, second, *, pins, audits, audit_pins, parent_meta):
    # The existing operator verifier imports the training dependencies.
    check(plan["kind"] == "worker", "worker evidence required")
    m._plan(plan)
    from state_receipts import compare

    return compare(
        plan,
        first,
        second,
        pins=pins,
        audits=audits,
        audit_pins=audit_pins,
        parent_meta=parent_meta,
    )["summary"]


def verify(plan, first, second, *, audits, peaks, starts, ends, supervisor, charge, pins):
    """Check one privately witnessed pair. Only return aggregate durations and diagnostics."""
    try:
        m._fields(
            pins, "parent_meta plan receipts audits peaks starts ends supervisor charge terminal"
        )
        check(
            pins["supervisor"] == m.digest(supervisor) and pins["charge"] == m.digest(charge),
            "unwitnessed host or bill",
        )
        for key in ("receipts", "audits", "peaks", "starts", "ends"):
            _list(pins[key], 2)
        for items in (pins["starts"], pins["ends"], starts, ends):
            for row in _list(items, 2):
                _list(row, m.WORLD)
        summary = _receipts(
            plan,
            first,
            second,
            pins=(pins["plan"], *pins["receipts"]),
            audits=_list(audits, 2),
            audit_pins=pins["audits"],
            parent_meta=pins["parent_meta"],
        )
        costs = _billing(plan, supervisor, charge, pins["terminal"])
        used, slots = set(), {}
        for i, receipt in enumerate((first, second)):
            mode = plan["order"][i]
            memory = state_peaks.verify(
                plan,
                receipt,
                _list(peaks, 2)[i],
                slot=i,
                pins=(pins["plan"], pins["receipts"][i], pins["peaks"][i]),
            )
            slots[mode] = _slot(
                plan, i, receipt, peaks[i], starts[i], ends[i], supervisor["windows"][i], pins, used
            )
            slots[mode].update(
                update_memory_ok=summary[mode]["below_memory_limits"],
                lifecycle_memory_ok=memory["lifecycle"]["below_memory_limits"],
            )
        spec = plan["identity"]["spec"]
        return dict(
            approved=False,
            arm=spec["arm"],
            width=spec["width"],
            first=plan["order"][0],
            observed_exact=summary["observed_exact"],
            modes=slots,
            **costs,
        )
    except (KeyError, IndexError, TypeError, OverflowError, AttributeError) as exc:
        raise ValueError("malformed paired lifetime evidence") from exc
