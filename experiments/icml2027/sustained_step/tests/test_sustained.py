"""Generated Gloo update parity, independent interval checks and invented memory."""

import json
from unittest import TestCase

from sustained_step.rehearse import launch


class TestSustained(TestCase):
    def test_cpu_prefix(self):
        # launch() checks each update against the trusted generated trajectory.
        report = json.loads(launch())
        self.assertEqual(report["version"], "sustained-step-v1")
        self.assertEqual((report["world"], report["width"], report["backend"]), (2, 256, "gloo"))
        self.assertTrue(report["synthetic"])
        self.assertFalse(report["approved"])
        self.assertEqual(report["credit_hours"], 0)
        self.assertIsNone(report["allocation"])
        self.assertEqual(len(report["workers"]), 2)
        elapsed = 0
        for i, u in enumerate(report["updates"], 1):
            self.assertEqual((u["step"], u["count"], u["state"]["count"]), (10882 + i, i, i))
            self.assertIsNone(u["sections"])
            self.assertEqual(u["seconds"], max(w["seconds"] for w in u["workers"]))
            self.assertEqual(u["throughput"], 4 * 256 / u["seconds"])
            self.assertGreaterEqual(u["elapsed_ns"] - elapsed + 1, u["seconds"] * 1e9)
            elapsed = u["elapsed_ns"]
            for w in u["workers"]:
                self.assertIsNone(w["memory"])
                self.assertIsNone(w["capacity"])
        self.assertGreaterEqual(report["workers"][0]["duration_ns"], elapsed)

    def test_memory_limits_and_straggler(self):
        from sustained_step.engine import _fit

        cap = 80_000_000_000
        allocation = dict(capacity=cap)
        workers = [
            dict(rank=i, seconds=1.0 + i,
                 capacity=cap, memory=dict(allocated=8*10**9, active=9*10**9,
                                           reserved=947*cap//1000, current=10**10,
                                           used=10**10, busy=None))
            for i in range(8)
        ]
        self.assertTrue(_fit(workers, allocation, 8.0))
        with self.assertRaises(ValueError):
            _fit(workers, allocation, 7.9)
        with self.assertRaises(ValueError):
            _fit(workers[1:], allocation, 8.0)
        workers[2]["memory"]["reserved"] += 1
        self.assertFalse(_fit(workers, allocation, 8.0))
        workers[2]["memory"]["reserved"] -= 1
        workers[4]["memory"]["used"] += 21 * cap // 1000
        self.assertFalse(_fit(workers, allocation, 8.0))
        workers[4]["memory"]["used"] -= 1
        self.assertTrue(_fit(workers, allocation, 8.0))
