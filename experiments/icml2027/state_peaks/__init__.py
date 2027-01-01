"""Optional rank-local lifecycle peaks. No launcher, device import or filesystem access."""

from contextlib import contextmanager
from types import FunctionType, SimpleNamespace

import state_measure as m
from vocab_qualify.protocol import check, sha

__all__ = ["start", "verify"]
PHASES = (
    ("setup", 0), ("parent", 0), ("parent_reset", 2),
    ("save", 3), ("snapshot", 4), ("teardown", len(m.EVENTS)),
)
KEYS = ("allocated", "active", "reserved")


def _local(fn, name, value):
    """Rebind one global in a private copy without requiring a framework import."""
    check(not fn.__closure__ and name in fn.__code__.co_names and name in fn.__globals__,
          "incompatible source")
    copy = FunctionType(fn.__code__, {**fn.__globals__, name: value}, fn.__name__, fn.__defaults__)
    copy.__kwdefaults__ = fn.__kwdefaults__
    return copy


# The normal live-parameter floor is inapplicable to partially built or released state.
# Retain the state_observe.memory field semantics and the original board estimator.
_memory = _local(m._memory, "LIVE_FLOOR", 0)


def _fraction(actual, total):
    # Some allocators report the fraction after truncating the cap to whole bytes.
    check(type(actual) is float and actual in (0.947, int(total * 0.947) / total),
          "allocator fraction not verified")
    return actual


def _counts(stats, field):
    values = {k: stats[f"{k}_bytes.all.{field}"] for k in KEYS}
    check(all(type(n) is int and n >= 0 for n in values.values()), "bad allocator counters")
    return values


def _samples(row, name, count, total):
    m._fields(row, "phase events elapsed_ns start end peak fraction")
    check(row["phase"] == name and type(row["events"]) is int and row["events"] == count
          and type(row["elapsed_ns"]) is int and 0 <= row["elapsed_ns"] < 2**63,
          "wrong phase or event cursor")
    _fraction(row["fraction"], total)
    peak = row["peak"]
    m._fields(peak, "allocated active reserved")
    for point in (row["start"], row["end"]):
        m._fields(point, "allocated active reserved used")
        check(all(type(x) is int for x in point.values())
              and 0 <= point["allocated"] <= point["active"] <= point["reserved"] <= point["used"] <= total
              and all(type(peak[k]) is int and point[k] <= peak[k] for k in KEYS),
              "invalid boundary or high-water readings")
    if name == "setup":
        check(all(row["start"][k] == 0 for k in KEYS), "late setup bracket")
    end = row["end"]
    sample = dict(**peak, current=end["reserved"], used=end["used"], busy=None)
    return _memory({"memory": sample}, total)


def _summary(rows):
    result = m._peaks([_samples(r, name, count, total) for r, name, count, total in rows])
    result["above_both_endpoints_bytes"] = {
        k: max(r["peak"][k] - max(r["start"][k], r["end"][k]) for r, *_ in rows)
        for k in KEYS
    }
    result["max_endpoint_board_fraction"] = max(
        max(r["start"]["used"], r["end"]["used"]) / total for r, _, _, total in rows
    )
    result["below_memory_limits"] = (
        result["max_reserved_fraction"] <= 0.947
        and max(result["peak_board_fraction"], result["max_endpoint_board_fraction"]) < 0.968
    )
    return result


def _header(plan, slot, rank):
    dev = plan["identity"]["devices"][rank]
    return dict(version="state-peaks-v1", plan=m.digest(plan), slot=slot, mode=plan["order"][slot],
                rank=rank, uuid=dev["uuid"], capacity=dev["memory"], allocator="native",
                requested=0.947, prior_allocated=dict.fromkeys(KEYS, 0))


def verify(plan, receipt, ranks, *, slot, pins):
    """Verify one eight-rank list against the separately witnessed complete mode receipt."""
    check(tuple(pins) == tuple(map(m.digest, (plan, receipt, ranks))), "wrong external witness")
    check(type(slot) is int and slot in (0, 1) and type(ranks) is list and len(ranks) == m.WORLD,
          "missing slot or rank")
    m._plan(plan)
    mode = plan["order"][slot]
    m._audit(receipt, plan, mode)
    body = m.digest({k: v for k, v in receipt.items() if k not in {"start_ns", "end_ns", "duration_ns"}})
    groups = {name: [] for name, _ in PHASES}
    for rank, record in enumerate(ranks):
        expected = dict(_header(plan, slot, rank), body_sha256=body)
        check(set(record) == set(expected) | {"readback", "phases"}
              and m._same({k: record[k] for k in expected}, expected)
              and type(record["phases"]) is list and len(record["phases"]) == len(PHASES),
              "crossed receipt, missing phase or wrong rank")
        total = expected["capacity"]
        actual = _fraction(record["readback"], total)
        last = 0
        for (name, count), row in zip(PHASES, record["phases"], strict=True):
            at = row["elapsed_ns"]
            check((at > last if count else at == 0) and row["fraction"] == actual,
                  "nonmonotonic rank mark or fraction drift")
            if rank == 0 and count:
                check(at == receipt["events"][count-1]["elapsed_ns"], "different update clock")
            groups[name].append((row, name, count, total))
            last = at
    return dict(approved=False, mode=mode, ranks=m.WORLD,
                phases={k: _summary(group) for k, group in groups.items()},
                lifecycle=_summary([entry for group in groups.values() for entry in group]))


def _controller():
    import state_controller
    return state_controller


class _Monitor:
    def __init__(self, plan, slot, rank, clock, cuda):
        self.api, self.rank, self.clock = cuda, rank, clock
        self.record = _header(plan, slot, rank)
        self.total = self.record["capacity"]
        self.rows = []
        self.failed = self.busy = self.closed = False
        dev = plan["identity"]["devices"][rank]
        check(clock.phase == "idle" and clock.previous == 0 and cuda.device_count() == m.WORLD
              and cuda.current_device() == rank and cuda.get_allocator_backend() == "native",
              "select the fresh rank-local native allocator first")
        props = cuda.get_device_properties(rank)
        check(props.total_memory == self.total and props.name == dev["device"] and props.uuid
              and sha(str(props.uuid).encode()) == dev["uuid"]
              and list(cuda.get_device_capability(rank)) == dev["cc"], "wrong device")
        self.record["prior_allocated"] = self._fresh()
        cuda.set_per_process_memory_fraction(self.record["requested"], rank)
        self.record["readback"] = _fraction(cuda.get_per_process_memory_fraction(rank), self.total)
        self._fresh()

    def _fresh(self):
        stats = self.api.memory_stats(self.rank)
        for field in ("current", "peak", "allocated", "freed"):
            check(_counts(stats, field) == self.record["prior_allocated"], "prior allocator activity")
        return _counts(stats, "allocated")

    def _sample(self, reset):
        api, rank = self.api, self.rank
        check(self.clock.phase == "idle" and api.current_device() == rank
              and api.current_stream(rank) == api.default_stream(rank)
              and _fraction(api.get_per_process_memory_fraction(rank), self.total) == self.record["readback"],
              "active timer, wrong stream or allocator drift")
        api.synchronize(rank)
        if reset:
            api.reset_peak_memory_stats(rank)
        free, total = api.mem_get_info(rank)
        check(type(free) is type(total) is int and total == self.total and 0 <= free <= total,
              "wrong device memory reading")
        stats = api.memory_stats(rank)
        current, peak = _counts(stats, "current"), _counts(stats, "peak")
        check(not reset or current == peak, "peak counters did not reset")
        return dict(**current, used=total-free), peak

    @contextmanager
    def _phase(self, name, count):
        try:
            check(not (self.failed or self.closed or self.busy) and len(self.rows) < len(PHASES)
                  and (name, count) == PHASES[len(self.rows)], "unexpected phase")
            self.busy = True
            mark = self.clock.previous
            check(type(mark) is int and (mark > self.rows[-1]["elapsed_ns"] if count else mark == 0),
                  "stale or skipped clock boundary")
            if name == "setup":
                self._fresh()
            before, _ = self._sample(True)
            yield
            after, peak = self._sample(False)
            check(not self.failed and mark == self.clock.previous, "update inside lifecycle phase")
            row = dict(phase=name, events=count, elapsed_ns=mark, start=before, end=after,
                       peak=peak, fraction=self.record["readback"])
            _samples(row, name, count, self.total)
            self.rows.append(row)
            self.busy = False
        except BaseException:
            self.failed = True
            raise

    def phase(self, name):
        """Use only around the external setup and teardown operations."""
        check(name in ("setup", "teardown"), "controller owns checkpoint phases")
        return self._phase(name, 0 if name == "setup" else len(m.EVENTS))

    def controller(self, trial, *, packet, restore, save):
        """Observe whole checkpoint operations including checks, collectives and nonwriters."""
        controller = _controller()
        cp = controller.cp

        def observed(t, name, fn, *args):
            count = len(t.order.events)
            check(t is trial and t.order.next == ("save" if name == "save" else "load"),
                  "unexpected trial boundary")
            with self._phase(name, count):
                return fn(t, *args)

        def read(t, transport, role, expected, pin):
            name = "parent_reset" if role == "parent" and t.order.events else role
            return observed(t, name, cp.restore, transport, role, expected, pin)

        def write(t, transport):
            return observed(t, "save", cp.snapshot, transport)

        try:
            check(not self.failed and not self.busy and len(self.rows) == 1
                  and trial.clock is self.clock and trial.rank == self.rank
                  and trial._tag == (self.record["plan"], self.record["slot"])
                  and trial.mode == self.record["mode"], "different worker trial")
            proxy = SimpleNamespace(name=cp.name, parent=cp.parent, restore=read, snapshot=write)
            run = _local(controller.run, "_drive", _local(controller._drive, "cp", proxy))
            body, audit = run(trial, packet=packet, restore=restore, save=save)
            check(len(self.rows) == 5 and len(trial.order.events) == len(m.EVENTS)
                  and trial.order.next == "closed" and m.digest(body) == audit["body_sha256"],
                  "incomplete controller")
            self.record["body_sha256"] = audit["body_sha256"]
            return body, audit
        except BaseException:
            self.failed = True
            raise

    def finish(self):
        check(not (self.closed or self.failed or self.busy) and len(self.rows) == len(PHASES)
              and "body_sha256" in self.record, "missing or invalid phases")
        self.closed = True
        return dict(self.record, phases=self.rows)


def start(plan, *, plan_pin, slot, rank, clock, cuda=None):
    """Call after local device selection and before process-group or model allocation."""
    spec = m._plan(plan)
    check(m.digest(plan) == plan_pin and type(slot) is int and slot in (0, 1)
          and type(rank) is int and 0 <= rank < m.WORLD and spec["allocator_fraction"] == 0.947,
          "wrong plan, rank, slot or allocator")
    if plan["kind"] == "worker":
        check(cuda is None, "worker requires the native device API")
        import torch
        from state_observe import Clock

        check(type(clock) is Clock, "worker clock required")
        cuda = torch.cuda
    else:
        check(cuda is not None, "synthetic plan requires an explicit mock")
    return _Monitor(plan, slot, rank, clock, cuda)
