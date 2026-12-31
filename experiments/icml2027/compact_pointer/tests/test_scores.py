"""Negative controls for CPU score acceptance and receipts."""

import unittest
from copy import deepcopy

import numpy as np

from compact_pointer import capture, report


class Audit(unittest.TestCase):
    def setUp(self):
        self.ref = np.ones((36, 2, 2, 4, 8, 32), dtype=np.float64)
        self.alt = self.ref.copy()
        self.flags = np.zeros((36, 2, 2, 8), dtype=np.bool_)
        self.flags[10, 1, 1, 0] = True
        self.good = dict(
            address_passed=True, timing=dict(primary=dict(ci95=[1.05, 1.1]))
        )

    def test_pass_and_control(self):
        self.alt[10, 1, 1, 1, 0, 0] += 1e-10
        results = report.scores(self.ref, self.alt, self.flags)
        self.assertEqual(results["restricted"]["different"], 1)
        self.assertEqual(results["mixed_redirected"]["different"], 1)
        self.assertTrue(report.verdict(self.good, results)["cpu_component_improved"])
        for bounds in ([1.0, 2.0], [None, None], None, [0.4, 0.7]):
            self.good["timing"]["primary"]["ci95"] = bounds
            v = report.verdict(self.good, results)
            self.assertTrue(v["numerical"])
            self.assertFalse(v["cpu_component_improved"])

    def test_rejects_global_disabled_or_large_drift(self):
        for j, k, err in (
            (0, 0, 1e-15),
            (0, 1, 1e-15),
            (10, 1, 1e-3),
            (10, 2, 1e-15),
            (10, 3, 1e-15),
        ):
            with self.subTest(j=j, k=k):
                trial = self.ref.copy()
                trial[j, 1, 1, k, 0, 0] += err
                out = report.verdict(
                    self.good, report.scores(self.ref, trial, self.flags)
                )
                self.assertEqual(
                    out, dict(numerical=False, cpu_component_improved=False)
                )
        self.good["address_passed"] = False
        self.assertFalse(
            report.verdict(self.good, report.scores(self.ref, self.alt, self.flags))[
                "numerical"
            ]
        )
        self.assertEqual(
            report.compare(np.array([0.0]), np.array([-0.0]), True)["violations"], 1
        )

    def test_rejects_bad_inputs(self):
        for invalid in (self.alt[:-1], self.alt.astype(np.float32), self.alt * np.nan):
            with self.assertRaises(ValueError):
                report.scores(self.ref, invalid, self.flags)

    def test_flags_and_order(self):
        trial = self.ref[10]
        mask = self.flags[10]
        old = np.ones((2, 18, 8, 32))
        flags = np.zeros((2, 6, 8), dtype=np.bool_)
        flags[:, [2, 5]] = mask
        original = (old, flags, None)
        native = (trial, mask, [])
        row = dict(
            scores=capture.c.encode(10, trial, mask, []),
            comparison=dict(passed=True, views=[dict(changed=n) for n in (0, 1, 0, 0)]),
        )
        capture.check(10, row, original, native)
        bad = deepcopy(row)
        bad["comparison"]["views"].reverse()
        with self.assertRaises(ValueError):
            capture.check(10, bad, original, native)
        changed = trial.copy()
        changed[1, 1, 0, 0, 0] += 1e-8
        bad = deepcopy(row)
        bad["scores"] = capture.c.encode(10, changed, mask, [])
        with self.assertRaises(ValueError):
            capture.check(10, bad, original, native)
