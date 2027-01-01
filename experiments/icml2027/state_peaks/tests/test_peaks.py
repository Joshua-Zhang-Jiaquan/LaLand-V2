"""Generated allocator and rank receipts only. No device or model modules needed."""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import state_measure as m
from state_measure.tests.test_pair import fixture
import state_peaks as peaks

G = 1 << 30


class Allocator:
    def __init__(self, rank=0):
        self.rank = rank
        self.used_elsewhere = 2 * G
        self.stats = {f"{k}_bytes.all.{f}": 0 for k in peaks.KEYS
                      for f in ("current", "peak", "allocated", "freed")}
        self.resets = self.syncs = 0
        self.clock = SimpleNamespace(phase="idle", previous=0)
        self.props = SimpleNamespace(name="mock H100", total_memory=80 * G,
                                     uuid=json.dumps(["uuid", rank], separators=(",", ":")))

    def device_count(self): return 8
    def current_device(self): return self.rank
    def current_stream(self, rank): return 0
    def default_stream(self, rank): return 0
    def get_allocator_backend(self): return "native"
    def get_device_properties(self, rank): return self.props
    def get_device_capability(self, rank): return 9, 0
    def memory_stats(self, rank): return dict(self.stats)

    def set_per_process_memory_fraction(self, value, rank):
        assert rank == self.rank and value == 0.947 and not any(self.stats.values())
        self.cap = int(value * self.props.total_memory) / self.props.total_memory

    def get_per_process_memory_fraction(self, rank):
        return self.cap

    def mem_get_info(self, rank):
        size = self.props.total_memory
        return size - self.used_elsewhere - self.stats["reserved_bytes.all.current"], size

    def synchronize(self, rank):
        self.syncs += 1

    def reset_peak_memory_stats(self, rank):
        assert self.clock.phase == "idle" and rank == self.rank
        self.resets += 1
        for key in peaks.KEYS:
            self.stats[f"{key}_bytes.all.peak"] = self.stats[f"{key}_bytes.all.current"]

    def set(self, value):
        for key in peaks.KEYS:
            name = f"{key}_bytes.all."
            v, old = value, self.stats[name + "current"]
            self.stats[name + ("allocated" if v > old else "freed")] += abs(v - old)
            self.stats[name + "current"] = v
            self.stats[name + "peak"] = max(v, self.stats[name + "peak"])


def restore(t, transport, role, expected, pin):
    transport(t, role)
    t.order.next = "update"


def snapshot(t, transport):
    if t.rank == 0:
        transport(t)
    t.order.next = "update"


cp = SimpleNamespace(restore=restore, snapshot=snapshot, parent=None, name=None)


def _drive(t, packet, read, save):
    # Emulate the four checkpoint boundaries and disjoint update counters.
    for count, name in ((0, "parent"), (2, "parent"), (3, "save"), (4, "snapshot"), (123, "closed")):
        while len(t.order.events) < count:
            t.clock.phase = "running"
            t.api.set(44 * G)
            t.api.set(6 * G)
            event = t.body["events"][len(t.order.events)]
            t.order.events.append(event)
            t.clock.previous = event["elapsed_ns"] + t.rank
            t.clock.phase = "idle"
        t.order.next = "closed" if name == "closed" else "save" if name == "save" else "load"
        if name == "save":
            cp.snapshot(t, save)
        elif name != "closed":
            cp.restore(t, read, name, None, None)
    return t.body, dict(body_sha256=m.digest(t.body))


def run(trial, *, packet, restore, save):
    return _drive(trial, packet, restore, save)


def begin(plan, api, slot=0):
    return peaks.start(plan, plan_pin=m.digest(plan), slot=slot, rank=api.rank,
                       clock=api.clock, cuda=api)


def measure(plan, receipt, slot, rank):
    api = Allocator(rank)
    monitor = begin(plan, api, slot)
    with monitor.phase("setup"):
        api.set(6 * G)
    body = {k: v for k, v in receipt.items() if k not in ("start_ns", "end_ns", "duration_ns")}
    trial = SimpleNamespace(
        rank=rank, clock=api.clock, _tag=(m.digest(plan), slot), mode=body["mode"],
        order=SimpleNamespace(events=[]), api=api, body=body,
    )

    def transport(t, role="save"):
        api.set((25 if role == "save" else 10 + rank) * G)
        api.set(6 * G)

    controller = SimpleNamespace(cp=cp, run=run, _drive=_drive)
    with patch.object(peaks, "_controller", return_value=controller):
        monitor.controller(trial, packet=None, restore=transport, save=transport)
    with monitor.phase("teardown"):
        api.set(0)
    assert api.resets == 6 and api.syncs == 12
    return monitor.finish()


def verify(plan, receipt, records, slot=0):
    return peaks.verify(plan, receipt, records, slot=slot, pins=map(m.digest, (plan, receipt, records)))


class Peaks(TestCase):
    def test_all_ranks_per_slot_and_writer_only_save(self):
        plan, *pair = fixture("D2", 262144, reverse=True)
        prior = m.digest(pair)
        for slot, receipt in enumerate(pair):
            records = [measure(plan, receipt, slot, r) for r in range(8)]
            summary = verify(plan, receipt, json.loads(json.dumps(records)), slot)
            self.assertEqual(summary["mode"], plan["order"][slot])
            self.assertEqual(summary["lifecycle"]["rank_samples"], 48)
            self.assertEqual(summary["lifecycle"]["reserved_peak_bytes"], 25 * G)
            self.assertEqual(summary["lifecycle"]["peak_board_estimate_bytes"], 27 * G)
            self.assertEqual(summary["phases"]["parent_reset"]["reserved_peak_bytes"], 17 * G)
            self.assertEqual(summary["phases"]["save"]["rank_samples"], 8)
            self.assertEqual(summary["phases"]["save"]["above_both_endpoints_bytes"]["active"], 19 * G)
            self.assertEqual(records[1]["phases"][3]["peak"]["reserved"], 6 * G)
            self.assertEqual(records[0]["phases"][-1]["end"]["allocated"], 0)
            self.assertFalse(summary["approved"])
        self.assertEqual(m.digest(pair), prior)
        self.assertEqual(_drive.__globals__["cp"].restore, restore)

    def test_initial_checks_and_runtime_drift(self):
        plan = fixture()[0]
        api = Allocator()
        api.set(1)
        api.set(0)
        api.reset_peak_memory_stats(0)
        with self.assertRaisesRegex(ValueError, "prior allocator"):
            begin(plan, api)
        self.assertFalse(hasattr(api, "cap"))
        for field, value in (("get_per_process_memory_fraction", lambda rank: 1.0),
                             ("get_allocator_backend", lambda: "cudaMallocAsync")):
            bad = Allocator()
            setattr(bad, field, value)
            with self.assertRaises(ValueError):
                begin(plan, bad)
        for flag in ("drift", "running", "wrapped"):
            api = Allocator()
            monitor = begin(plan, api)
            if flag == "running":
                api.clock.phase = "running"
            with self.assertRaises(ValueError):
                with monitor.phase("setup"):
                    if flag == "drift":
                        api.cap = 0.9
                    api.clock.previous = 1
            self.assertEqual(api.resets, int(flag != "running"))
            with self.assertRaises(ValueError):
                monitor.finish()

    def test_tamper_or_missing_evidence(self):
        plan, first, _ = fixture()
        records = [measure(plan, first, 0, r) for r in range(8)]
        for mutate in (
            lambda a: a.pop(), lambda a: a.reverse(), lambda a: a[1]["phases"].pop(),
            lambda a: a[1].update(body_sha256=m.digest("other")),
            lambda a: a[2]["phases"][2].update(events=3),
            lambda a: a[3]["phases"][4]["peak"].update(allocated=1),
            lambda a: a[4]["phases"][1].update(fraction=0.95),
            lambda a: a[0]["phases"][4].update(elapsed_ns=2**58),
            lambda a: a[0].update(slot=False), lambda a: a[5]["prior_allocated"].update(active=10),
        ):
            bad = deepcopy(records)
            mutate(bad)
            with self.assertRaises(ValueError):
                verify(plan, first, bad)
        with self.assertRaisesRegex(ValueError, "external witness"):
            peaks.verify(plan, first, records, slot=0, pins=["bad"] * 3)
        records[-1]["phases"][2]["peak"]["reserved"] = 76 * G
        self.assertFalse(verify(plan, first, records)["lifecycle"]["below_memory_limits"])

    def test_same_board_estimator_as_update_reader(self):
        from pathlib import Path
        import runpy

        # Only load the existing pure clock and allocator reader, avoiding its model package.
        source = Path(peaks.__file__).resolve().parent.parent / "state_observe/timing.py"
        read = runpy.run_path(str(source))["memory"]
        row = dict(phase="save", events=3, elapsed_ns=30, fraction=0.947,
                   start=dict(allocated=5*G, active=6*G, reserved=8*G, used=10*G),
                   end=dict(allocated=5*G, active=7*G, reserved=9*G, used=12*G),
                   peak=dict(allocated=8*G, active=10*G, reserved=15*G))
        stats = {f"{k}_bytes.all.peak": v for k, v in row["peak"].items()}
        stats["reserved_bytes.all.current"] = 9*G
        original = read(stats, free=68*G, total=80*G, capacity=80*G)
        self.assertEqual(peaks._samples(row, "save", 3, 80*G),
                         m._memory(dict(memory=original), 80*G))
        row["start"]["used"] = 79*G
        summary = peaks._summary([(row, "save", 3, 80*G)])
        self.assertFalse(summary["below_memory_limits"])
        self.assertEqual(summary["max_endpoint_board_fraction"], 79/80)

    def test_allocated_and_freed_before_setup_or_failed_phase(self):
        plan = fixture()[0]
        api = Allocator()
        monitor = begin(plan, api)
        api.set(1)
        api.set(0)
        with self.assertRaisesRegex(ValueError, "prior allocator activity"):
            with monitor.phase("setup"):
                self.fail("should reject before starting")
        self.assertEqual(api.resets, 0)
        monitor = begin(plan, Allocator())
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            with monitor.phase("setup"):
                raise RuntimeError("simulated")
        with self.assertRaises(ValueError):
            monitor.finish()
