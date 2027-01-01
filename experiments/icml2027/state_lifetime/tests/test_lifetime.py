"""Invented records, clocks and exits only. No worker, real hardware or Torch."""

from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import state_lifetime as lifetime
import state_measure as m
from state_measure.tests.test_pair import fixture
from state_peaks.tests.test_peaks import measure

NS = 10**9
BOOT = 10 * NS


def bounds(start, end):
    return dict(start_ns=start, origin_ns=start - BOOT, stop_ns=end - BOOT, end_ns=end)


def generated(controller=None):
    if controller is None:
        plan, *receipts = fixture(reverse=True)
    else:
        plan, receipts, proofs = controller
    identity = plan["identity"]
    starts, ends, peaks, audits, windows = [], [], [], [], []
    for i, rec in enumerate(receipts):
        rec["end_ns"] += 5 * NS
        rec["duration_ns"] += 5 * NS
        parts = [measure(plan, rec, i, rank) for rank in range(8)]
        proof = (
            dict(mode=rec["mode"], body_sha256=parts[0]["body_sha256"])
            if controller is None
            else proofs[i]
        )
        window = dict(
            mode=rec["mode"],
            exits=[],
            **bounds(rec["start_ns"] - NS, rec["end_ns"] + NS),
        )
        entries, closes = [], []
        for r, part in enumerate(parts):
            pid = 100 + i * 8 + r
            wall = rec["start_ns"] - r * 10**6
            end = rec["end_ns"] + r * 2 * 10**6
            clock = SimpleNamespace(
                phase="idle",
                previous=0,
                start_ns=wall,
                origin=wall - BOOT,
                last=wall - BOOT,
            )
            with patch.object(lifetime, "getpid", return_value=pid):
                a = lifetime.start(
                    plan, plan_pin=m.digest(plan), slot=i, rank=r, clock=clock
                )
                clock.previous = part["phases"][-1]["elapsed_ns"]
                clock.finish = lambda: dict(
                    start_ns=wall, end_ns=end, duration_ns=end - wall
                )
                clock.last = end - BOOT
                b = lifetime.finish(
                    a, start_pin=m.digest(a), clock=clock, peak=part, audit=proof
                )
            entries.append(a)
            closes.append(b)
            window["exits"].append(
                dict(
                    rank=r,
                    pid=pid,
                    exit_code=0,
                    opening=m.digest(a),
                    closing=m.digest(b),
                    spawn_ns=window["origin_ns"] + 1,
                    reaped_ns=window["stop_ns"] - 1,
                )
            )
        peaks.append(parts)
        starts.append(entries)
        ends.append(closes)
        audits.append(proof)
        windows.append(window)
    host = dict(
        version="state-lifetime-v1",
        plan=m.digest(plan),
        allocation=identity["allocation"],
        node=identity["devices"][0]["node"],
        windows=windows,
        **bounds(windows[0]["start_ns"] - NS, windows[1]["end_ns"] + NS),
    )
    terminal = dict(
        allocation=identity["allocation"],
        raw=m.digest("invented"),
        status="job_succeeded",
        cards=8,
        running_time_ms=2000000,
        max_running_time_ms=2400000,
    )
    charge = dict(
        terminal=terminal, supervisor=m.digest(host), charged_h100_ms=16000000
    )
    pins = dict(
        parent_meta=(
            m.digest("parent")
            if controller is None
            else proofs[0]["parent_meta_sha256"]
        ),
        plan=m.digest(plan),
        receipts=list(map(m.digest, receipts)),
        audits=list(map(m.digest, audits)),
        peaks=list(map(m.digest, peaks)),
        starts=[list(map(m.digest, a)) for a in starts],
        ends=[list(map(m.digest, b)) for b in ends],
        supervisor=m.digest(host),
        terminal=m.digest(terminal),
        charge=m.digest(charge),
    )
    return (plan, *receipts), dict(
        audits=audits,
        starts=starts,
        ends=ends,
        peaks=peaks,
        supervisor=host,
        charge=charge,
        pins=pins,
    )


class Closure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair, cls.data = generated()

    def test_synthetic_never_worker(self):
        with self.assertRaisesRegex(ValueError, "worker evidence"):
            lifetime.verify(*self.pair, **self.data)

        renamed = dict(self.pair[0], kind="worker")
        with self.assertRaisesRegex(ValueError, "hardware receipt type"):
            lifetime.verify(renamed, *self.pair[1:], **self.data)

    def test_opening_cannot_change_during_teardown(self):
        a = self.data["starts"][0][0]
        part = self.data["peaks"][0][0]
        clock = SimpleNamespace(
            start_ns=a["start_ns"],
            origin=a["origin_ns"],
            previous=part["phases"][-1]["elapsed_ns"],
        )
        with patch.object(lifetime, "getpid", return_value=a["pid"]):
            for key in ("start_ns", "pid", "rank"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    lifetime.finish(
                        {**a, key: a[key] + 1},
                        start_pin=m.digest(a),
                        clock=clock,
                        peak=part,
                        audit=self.data["audits"][0],
                    )

    def test_integrated_clocks(self):
        def paired(*args, pins, audits, audit_pins, parent_meta):
            self.assertEqual(audits, self.data["audits"])
            self.assertEqual(audit_pins, list(map(m.digest, audits)))
            self.assertEqual(parent_meta, m.digest("parent"))
            return m.compare(*args, pins=pins)

        before = m.digest(self.data)
        with patch.object(lifetime, "_receipts", paired):
            result = lifetime.verify(*self.pair, **self.data)
        self.assertEqual(m.digest(self.data), before)
        self.assertFalse(result["approved"])
        self.assertEqual(result["first"], "state_device")
        self.assertEqual(result["charged_h100_hours"], 16000000 / 3600000)
        self.assertEqual(
            result["billed_ns"],
            sum(
                result[k + "_ns"]
                for k in (
                    "before",
                    "paired_supervisor",
                    "between",
                    "after",
                    "outside_supervisor",
                )
            ),
        )
        for mode, row in result["modes"].items():
            self.assertTrue(row["lifecycle_memory_ok"] and row["update_memory_ok"])
            self.assertEqual(row["before_writer_ns"], 7 * 10**6)
            self.assertEqual(row["after_writer_ns"], 14 * 10**6)
            self.assertEqual(row["rank_span_ns"], row["writer_ns"] + 21 * 10**6)
        public = json.dumps(result, allow_nan=False)
        for item in ("uuid", "pid", "start_ns", "terminal", self.data["pins"]["plan"]):
            self.assertNotIn(item, public)

    def test_mutated_allocation(self):
        for fault in (
            "overlap",
            "mixed",
            "late",
            "terminal",
            "under",
            "double",
            "extra",
            "status",
            "timeout",
            "count",
            "boolean",
            "unbound",
        ):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                host = deepcopy(self.data["supervisor"])
                charge = deepcopy(self.data["charge"])
                t = charge["terminal"]
                x, y = host["windows"]
                if fault == "overlap":
                    x.update(bounds(x["start_ns"], y["start_ns"] + 1))
                elif fault == "mixed":
                    host["node"] = m.digest("different")
                elif fault == "late":
                    y.update(bounds(y["start_ns"], host["end_ns"] + 1))
                elif fault == "terminal":
                    t["allocation"] = m.digest("other")
                elif fault == "under":
                    t["running_time_ms"] = 1000000
                    charge["charged_h100_ms"] = 8000000
                elif fault == "double":
                    charge["charged_h100_ms"] *= 2
                elif fault == "extra":
                    charge["mode_charge"] = 10
                elif fault == "status":
                    t["status"] = "job_stopped"
                elif fault == "timeout":
                    t["max_running_time_ms"] = 1000
                elif fault == "count":
                    t["cards"] = 16
                elif fault == "boolean":
                    t["cards"] = True
                charge["supervisor"] = m.digest(host)
                pin = m.digest("unrelated") if fault == "unbound" else m.digest(t)
                lifetime._billing(self.pair[0], host, charge, pin)

    def test_resealed_rank_faults(self):
        for fault in (
            "missing",
            "early-exit",
            "late-spawn",
            "late-teardown",
            "no-final",
            "writer",
            "open",
            "wrong-peak",
            "audit",
            "reuse",
            "mark",
            "stale",
            "exit",
            "swapped",
            "extra",
            "bool",
            "mode",
            "wall",
            "projected",
            "origin",
        ):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                e = deepcopy(self.data)
                rank = 0 if fault == "writer" else 7
                a = e["starts"][0][rank]
                b = e["ends"][0][rank]
                w = e["supervisor"]["windows"][0]
                proc = w["exits"][rank]
                peaks = e["peaks"][0]
                used = set()
                if fault == "missing":
                    w["exits"].pop()
                elif fault == "early-exit":
                    proc["reaped_ns"] = b["stop_ns"] - 1
                elif fault == "late-spawn":
                    proc["spawn_ns"] = a["origin_ns"] + 1
                elif fault in ("late-teardown", "no-final", "writer"):
                    delta = {"late-teardown": 2 * NS, "no-final": -6 * NS, "writer": 1}[
                        fault
                    ]
                    b["stop_ns"] += delta
                    b["clock"]["end_ns"] += delta
                    b["clock"]["duration_ns"] += delta
                elif fault == "open":
                    a["pid"] += 1
                elif fault == "wrong-peak":
                    b["peak"] = m.digest(peaks[1])
                elif fault == "audit":
                    b["audit"] = e["pins"]["audits"][1]
                elif fault == "reuse":
                    used.add(proc["pid"])
                elif fault == "mark":
                    peaks[rank]["phases"][2]["elapsed_ns"] -= 3 * NS
                    b["peak"] = m.digest(peaks[rank])
                elif fault == "stale":
                    b["opening"] = m.digest("different")
                elif fault == "exit":
                    proc["exit_code"] = 1
                elif fault == "swapped":
                    w["exits"].reverse()
                elif fault == "extra":
                    a["unverified"] = True
                elif fault == "bool":
                    proc["exit_code"] = False
                elif fault == "mode":
                    w["mode"] = "native"
                elif fault == "projected":
                    a["start_ns"] += 1100000000
                    b["clock"]["start_ns"] += 1100000000
                elif fault == "wall":
                    b["clock"]["end_ns"] -= 3 * NS
                else:
                    a["origin_ns"] -= 1
                if fault != "stale":
                    b["opening"] = m.digest(a)
                pins = e["pins"]
                proc["opening"] = pins["starts"][0][rank] = m.digest(a)
                proc["closing"] = pins["ends"][0][rank] = m.digest(b)
                lifetime._slot(
                    self.pair[0],
                    0,
                    self.pair[1],
                    peaks,
                    e["starts"][0],
                    e["ends"][0],
                    w,
                    pins,
                    used,
                )

    def test_frozen_outer_pins_and_counts(self):
        for fault in ("host", "charge", "open", "close", "extra"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                e = deepcopy(self.data)
                if fault == "host":
                    e["supervisor"]["end_ns"] += 1
                elif fault == "charge":
                    e["charge"]["charged_h100_ms"] += 1
                elif fault == "extra":
                    e["pins"]["other"] = True
                elif fault == "open":
                    e["pins"]["starts"][1].pop()
                else:
                    e["ends"][1].pop()
                with patch.object(
                    lifetime, "_receipts", side_effect=AssertionError("too late")
                ):
                    lifetime.verify(*self.pair, **e)


if __name__ == "__main__":
    unittest.main()
