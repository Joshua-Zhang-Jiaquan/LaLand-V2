import unittest
from unittest import mock
import numpy as np
from cache_131 import engine as c
from cache_131.run import decisions, run, endpoint
from suffix_cache import engine as prior


class Controls(unittest.TestCase):
    def samples(self):
        left = np.arange(c.LENGTH, dtype=np.uint32) + 1
        right = left + 400
        p = c.LENGTH - c.TARGETS
        left[p - 16 : p] = left[c.EXCHANGE - 17 : c.EXCHANGE - 1]
        left[p] = left[c.EXCHANGE - 1]
        return left, right

    def test_control_lengths(self):
        a, b = self.samples()
        s, g, f, x = c.histories(a, b)
        self.assertEqual(
            (len(s), len(g), len(f), len(x)), (65536, 65792, 131072, 131072)
        )
        self.assertTrue(np.array_equal(g, x[c.EXCHANGE :]))
        self.assertTrue(np.array_equal(x[: c.EXCHANGE], b[: c.EXCHANGE]))
        self.assertEqual(prior.HORIZONS, (4096, 16384, 65536))
        with self.assertRaises(ValueError):
            c.histories(a[:-2], b)
        with self.assertRaises(ValueError):
            c.histories(b, b.astype(float))

    def test_last_eligible_successor_and_independent_audit(self):
        a, b = self.samples()
        base = np.full((2, 2, 256), 8.0, np.float64)
        base[1, 0] += 1.0
        values, old, count, extra, maxima, _ = c.one(a, b, base)
        self.assertTrue(old[0])
        self.assertEqual(extra["correct_remote"], int(old.sum()))
        self.assertGreater(extra["changed_by_length"], 0)
        self.assertTrue((values[:, :, 2, :, 0] < values[:, :, 1, :, 0]).all())
        self.assertEqual(count["full"]["positions"], c.LENGTH)
        self.assertLess(max(maxima), 2e-10)
        self.assertTrue(np.array_equal(values[0, 1], values[1, 1]))
        self.assertTrue(np.array_equal(values[0, :, 0], values[0, :, 1]))
        with mock.patch.object(c.oracle, "_scan", return_value=()):
            with self.assertRaises(ValueError):
                c.rows_for(a)

    def test_causal_update(self):
        a, _ = self.samples()
        change = a.copy()
        change[-256:] = 0
        before = c.rows_for(a)
        after = c.rows_for(change)
        self.assertEqual(before[0], after[0])
        change = a.copy()
        change[-104:] = 42
        after = c.rows_for(change)
        self.assertEqual(before[:153], after[:153])
        base = np.ones(256)
        r = c.verify_scores(before, a[-256:], base)[0]
        s = c.verify_scores(after, change[-256:], base)[0]
        self.assertTrue(np.array_equal(r[:, :152], s[:, :152]))
        with mock.patch.object(c.oracle, "_losses", return_value=np.zeros_like(r)):
            with self.assertRaises(ValueError):
                c.verify_scores(before, a[-256:], base)

    def test_invalid_or_unsupported(self):
        for step in (True, 10882, 10881, 11395):
            with self.assertRaises(ValueError):
                endpoint(None, None, step, None, "0" * 64, "0" * 64)
        with self.assertRaises(ValueError):
            run(None, None, [], [], [])
        rows = {
            k: dict(ci95=[0.001, 0.002])
            for k in (
                "posterior_length",
                "posterior_swap",
                "posterior_gain",
                "over_fixed",
                "over_static",
                "extra",
            )
        }

        def assess():
            return decisions(dict(scores=dict(neural65=rows)))

        self.assertTrue(assess()["adaptive"])
        rows["extra"]["ci95"][0] = 0
        self.assertEqual(assess(), dict(adaptive=False, lexical=True))
        rows["posterior_swap"]["ci95"][0] = 0
        self.assertEqual(assess(), dict(adaptive=False, lexical=False))
