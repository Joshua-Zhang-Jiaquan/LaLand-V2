"""Generated schedules and integer-duration arithmetic without reading a real clock."""

from unittest import TestCase
from unittest.mock import patch
import gc

import numpy as np

from rate_kernel import measure as m
from rate_kernel.stats import render, summarize


def source(a, b, c):
    rows = {}
    for i in m.HISTORIES:
        cells = {}
        for k in m.SHAPES:
            group = []
            for sequence in m.schedule(i, k):
                item = {}
                for name in sequence:
                    duration = dict(Q=a, Python=b, Compiled=c)[name]*m.REPEATS[k]
                    item[name] = (duration, duration+1)
                group.append(item)
            cells[k] = group
        rows[i] = cells
    return rows


class TestClock(TestCase):
    def test_parent(self):
        from rate_kernel import eligible
        self.assertEqual(eligible()["step"], 11778)

    def test_roster(self):
        for i in m.HISTORIES:
            for k in m.SHAPES:
                orders = m.schedule(i, k)
                self.assertEqual(set(orders), set(m.ORDERS))
                for place in range(3):
                    for p in m.PATHS:
                        self.assertEqual(sum(seq[place] == p for seq in orders), 2)

    def test_cutoff(self):
        p = summarize(source(100, 150, 130))
        self.assertTrue(p["decisions"]["advance"])
        self.assertFalse(summarize(source(100, 130, 130))["decisions"]["advance"])
        self.assertFalse(summarize(source(100, 150, 131))["decisions"]["advance"])
        self.assertEqual(p["clocks"]["single"]["cpu"]["milliseconds"]["Q"], .0001)
        self.assertIn("1.3000", render(p))

    def test_ratios_before_median(self):
        x = source(100, 110, 80)
        for i in m.HISTORIES[:4]:
            for row in x[i]["batch"]:
                row["Q"] = (400, 400)
        r = summarize(x)
        self.assertEqual(r["clocks"]["batch"]["cpu"]["ratios"]["Q"]["median"], .5)
        self.assertEqual(r["clocks"]["single"]["cpu"]["ratios"]["Q"]["median"], .8)

    def test_reject(self):
        x = source(100, 150, 130)
        x[0]["batch"][2] = dict(reversed(x[0]["batch"][2].items()))
        with self.assertRaises(ValueError):
            summarize(x)
        y = source(100, 150, 0)
        with self.assertRaises(ValueError):
            summarize(y)

    def test_run(self):
        times = iter(range(1000))
        output = np.ones((1, 7), np.float32)
        def generate():
            return output.copy()
        calls = {k: generate for k in m.PATHS}
        reference = {k: output for k in m.PATHS}
        before = gc.isenabled()
        with patch.object(m.time, "process_time_ns", side_effect=lambda: next(times)), \
                patch.object(m.time, "perf_counter_ns", side_effect=lambda: next(times)):
            z = m.measure(calls, reference, 61, "single")
        self.assertTrue(all(v == (1, 3) for row in z for v in row.values()))
        self.assertEqual(gc.isenabled(), before)
        with self.assertRaises(ValueError):
            m._compare(np.array([-0.], np.float32), np.array([0.], np.float32))
