import json
from pathlib import Path
import unittest
import numpy as np

from history_strata import classify, describe, grouped_screen, READERS
from history_strata.table import render

ROOT = Path(__file__).resolve().parents[1]


class TestGroups(unittest.TestCase):
    def test_boundary_and_causal_update(self):
        x = np.arange(16384, dtype=np.uint32)
        x[16128:16135] = [12287, 12288, 16127, 17000, 17000, 12287, 0]
        row = classify(x)
        self.assertEqual(row[:7].tolist(), [0, 1, 1, 3, 2, 2, 0])
        x[16134:] = 12287
        np.testing.assert_array_equal(row[:6], classify(x)[:6])
        x[12288] = 0
        self.assertEqual(classify(x)[6], 2)
        with self.assertRaises(ValueError):
            classify(x[:-1])

    def test_small_groups(self):
        groups = np.full((64, 256), 3, dtype=np.uint8)
        groups[0, 0] = 0
        l = {k: np.ones((64, 256)) for k in READERS}
        h = {k: np.zeros((64, 256), bool) for k in READERS}
        l["contextual"][0, 0] = 0.
        h["contextual"][0, 0] = True
        result = describe(groups, l, h)
        q = result["contributions"]
        self.assertEqual(q[0]["corrected"], 1)
        self.assertEqual(q[0]["loss"]["mean"], 1 / 16384)
        self.assertIsNone(q[1]["inside_loss"])
        self.assertEqual(q[1]["loss"]["mean"], 0.)
        self.assertTrue(q[1]["loss"]["descriptive"])

    def test_balanced_ties_and_shape(self):
        g = np.full((64, 256), 3, np.uint8)
        old = np.zeros((64, 2))
        new = np.zeros_like(old)
        old[:32, 0] = 1.
        new[32:, 1] = 1.
        result = grouped_screen(g, old, new)
        self.assertEqual(result["domains_tied_at_boundary"], 4)
        self.assertEqual(result["halves"][0]["loss"], 1.)
        self.assertEqual(result["halves"][1]["points"], 100.)
        new[1, 1] = .1
        with self.assertRaises(ValueError):
            grouped_screen(g, old, new)

    def test_aggregate(self):
        r = json.loads((ROOT / "result.json").read_bytes())
        self.assertEqual(render(r), (ROOT / "TABLES.md").read_text())
        r["forecasts"]["contributions"][0]["targets"] -= 1
        with self.assertRaises(ValueError):
            render(r)


if __name__ == "__main__":
    unittest.main()
