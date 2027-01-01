"""Invented receipts. No teacher, training corpus, checkpoints or hardware are read."""

from copy import deepcopy
import json
from math import inf, nan
import unittest

from generated_device.tests.test_verify_result import fixture, pin, state
from sustained_protocol import commits, validate, _lr


def fake():
    ref = fixture()
    start = 10**18
    duration = 2000 * 10**9
    report = {k: deepcopy(ref[k]) for k in (
        "synthetic", "approved", "credit_hours", "backend", "world", "width", "arm",
        "seed", "teacher_seed", "teacher_source", "torch", "settings", "initial", "allocation"
    )}
    report.update(
        version="sustained-step-v1", mode="state_device",
        workers=[dict(start_ns=start + i, end_ns=start + duration + i, duration_ns=duration)
                 for i in range(8)], updates=[],
    )
    for n, data in enumerate(commits(), start=1):
        metrics = dict(ref["updates"]["c1"]["metrics"], lr=_lr(n))
        assert n > 2 or metrics == ref["updates"][f"c{n}"]["metrics"]
        observed = state(n) if n in (1, 2, 120) else None
        if observed:
            del observed["preclip"]
        workers = [dict(
            rank=i, seconds=9.3 + i / 10, capacity=80 << 30,
            memory=dict(allocated=11 << 30, active=12 << 30, reserved=15 << 30,
                        current=13 << 30, used=14 << 30, busy=0.51),
        ) for i in range(8)]
        report["updates"].append(dict(
            step=10882+n, count=n, data=data, metrics=metrics, seconds=10.0,
            throughput=209715.2, elapsed_ns=n * 11 * 10**9,
            workers=workers, state=observed,
            sections=[[0.1, 0.4, 1.0, 2.5] * 2 + [0.06, 0.14] for _ in workers]
            if 9 <= n <= 16 else None,
        ))
    return report, ref


class TestSustained(unittest.TestCase):
    def test_complete_trace(self):
        raw, ref = fake()
        saved = deepcopy(raw)
        out = validate(raw, ref)
        self.assertEqual(raw, saved)
        self.assertEqual(out, validate(json.loads(json.dumps(raw)), ref))
        self.assertTrue(out["synthetic"])
        self.assertFalse(out["approved"])
        self.assertEqual(out["credit_hours"], 0)
        self.assertTrue(out["matches_arithmetic"] and out["cap_passed"])
        self.assertTrue(out["usable_for_feasibility"])
        self.assertEqual(out["memory"]["rank_samples"], 960)
        self.assertEqual(out["measured_memory"]["rank_samples"], 800)
        self.assertEqual(out["total_positions"], 251658240)
        self.assertEqual(out["rates"]["positions"], 209715200)
        self.assertEqual(out["rates"]["synchronized"]["positions_per_second"], 209715.2)
        self.assertEqual(out["rates"]["wall"]["seconds"], 1100.)
        self.assertEqual(out["max_worker_seconds"], 2000.0)
        self.assertEqual(out["warmup_sections"]["all"]["observations"], 64)
        self.assertAlmostEqual(out["warmup_sections"]["all"]["phases"]["backward"]["mean_ms"], 5000.)
        for key in ("weights", "start_ns", "groups", "step", "inputs", "metrics_raw"):
            self.assertNotIn('"' + key + '"', json.dumps(out))

    def test_keep_negative_evidence(self):
        raw, ref = fake()
        # A different digest cannot show how numerically close the models were.
        raw["updates"][0]["state"]["clipped"]["sha256"] = pin("different")
        raw["updates"][0]["workers"][1]["memory"]["reserved"] = 78 << 30
        raw["updates"][20]["workers"][3]["memory"]["busy"] = None
        out = validate(raw, ref)
        self.assertFalse(out["cap_passed"] or out["matches_arithmetic"])
        self.assertFalse(out["usable_for_feasibility"])
        self.assertTrue(out["first_two"][0]["metrics"] and out["first_two"][1]["state"])
        self.assertFalse(out["first_two"][0]["state"])
        self.assertEqual(out["measured_memory"]["busy_rank_samples"], 799)
        self.assertIsNone(out["measured_memory"]["mean_busy_fraction"])
        self.assertAlmostEqual(out["memory"]["peak_board_fraction"], 79/80)

    def test_either_violation_excludes_a_timing_claim(self):
        for high_memory in (False, True):
            raw, ref = fake()
            if high_memory:
                raw["updates"][-1]["workers"][0]["memory"]["reserved"] = 77 << 30
            else:
                raw["updates"][1]["metrics"]["grad"] += 1e-7
            out = validate(raw, ref)
            self.assertEqual(out["matches_arithmetic"], high_memory)
            self.assertNotEqual(out["cap_passed"], high_memory)
            self.assertFalse(out["usable_for_feasibility"])

    def test_malformed(self):
        raw, ref = fake()
        for path, value in (
            (("approved",), 0), (("credit_hours",), True), (("version",), "new"),
            (("seed",), 43), (("mode",), "native"), (("arm",), "D1"),
            (("torch",), "2.9.0"), (("initial", "teacher"), pin("other")),
            (("allocation","capacity"), 79 << 30),
            (("workers",1,"end_ns"), 1), (("workers",0,"duration_ns"), 1),
            (("updates",), raw["updates"][:-1]),
            (("updates",119,"state"), None), (("updates",25,"state"), raw["updates"][0]["state"]),
            (("updates",0,"count"), True), (("updates",1,"data"), raw["updates"][0]["data"]),
            (("updates",1,"state","groups"), pin("changed")),
            (("updates",10,"workers",1,"rank"), 0), (("updates",1,"elapsed_ns"), 2000000000),
            (("updates",6,"workers",3,"memory","used"), 1),
            (("updates",0,"workers",4,"memory","busy"), 1.5),
            (("updates",38,"workers",4,"seconds"), 12.0),
            (("updates",49,"workers",4,"seconds"), True),
            (("updates",33,"throughput"), 100.0), (("updates",119,"seconds"), nan),
            (("updates",81,"metrics","lr"), 0.0), (("updates",3,"metrics","objective"), 3.0),
            (("updates",33,"metrics","grad"), inf), (("updates",99,"metrics","state_loss"), 0.0),
            (("updates",119,"state","moments"), raw["updates"][1]["state"]["moments"]),
            (("updates",2,"step"), 10890), (("updates",9,"data"), pin("wrong")),
        ):
            with self.subTest(path=path):
                item = deepcopy(raw)
                loc = item
                for k in path[:-1]:
                    loc = loc[k]
                loc[path[-1]] = value
                with self.assertRaises(ValueError):
                    validate(item, ref)

    def test_reference_integrity(self):
        raw, ref = fake()
        ref["updates"]["c1"]["metrics"]["objective"] = 1.0
        with self.assertRaises(ValueError):
            validate(raw, ref)
