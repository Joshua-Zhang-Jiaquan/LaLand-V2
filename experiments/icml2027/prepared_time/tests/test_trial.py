"""Verify the timing path on a generated F2 with the same row and commit counts."""

import unittest
from unittest.mock import patch

import numpy as np

from prepared_incremental.tests.test_prepared import generated, ids, tiny
from prepared_incremental import Native, Incremental
from prepared_time.trial import clocks, trial
from incremental_time.audit import compare


def fast(net, x, cached):
    return tiny(Incremental if cached else Native, net, x, "D")


class TestTrial(unittest.TestCase):
    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            clocks([(1, 1)] * 6)

    def test_all(self):
        net = generated()
        x = ids(512)
        z = np.random.default_rng(16).integers(0, 96, 576).tolist()
        with patch("prepared_time.trial.original", fast), patch(
            "prepared_incremental._start", lambda net, x, key, cached: fast(net, x, cached)
        ):
            for prefix, future, repeat in ((x, x[48:112], True), (z[:512], z[512:], False)):
                for a, b in ("AC", "BD"):
                    results = []
                    for k in (a, b):
                        r, work, raw = trial(net, k, prefix, future, inspect=True, repeat=repeat)
                        if repeat:
                            clean = trial(net, k, prefix, future)
                            self.assertEqual(r["observed"], clean["observed"])
                        self.assertEqual(work["forward"]["table_casts"], 64 if k == a else 0)
                        self.assertEqual(work["body"], 2048 if a == "A" else 64)
                        results.append((r["observed"], raw))
                    self.assertEqual(results[0][0], results[1][0])
                    q = compare(results[0][1], results[1][1])
                    self.assertEqual(q["changed_decisions"], 0)
                    self.assertEqual(q["max_logit"], 0)
