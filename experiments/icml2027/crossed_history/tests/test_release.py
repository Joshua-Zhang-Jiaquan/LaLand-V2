"""Regression checks operate on the published group totals only."""

from copy import deepcopy
import unittest

from crossed_history.release import pages
from crossed_history.verify import ROOT, STATES, check, read


class CrossedRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read()

    def change(self, path, value):
        x = deepcopy(self.data)
        node = x
        for k in path[:-1]:
            node = node[k]
        self.assertIn(path[-1], node)
        node[path[-1]] = value
        with self.assertRaises(ValueError):
            check(x)

    def test_release(self):
        out = pages(self.data)
        self.assertEqual(len(out), 6)
        for key, content in out.items():
            self.assertEqual(content.encode(), (ROOT/key).read_bytes())

    def test_aligned(self):
        self.change(["linked_targets"], "0"*64)
        self.change(["source"], "f"*64)
        self.change(["seed"], 43)
        self.change(["outcomes", "one", "losses", 0, "mean"], 33.)

    def test_prefix_and_support(self):
        self.change(["controls", "prefix_forecast"], .01)
        self.change(["controls", "checks"], 90)
        self.change(["work", "gates", "Z", "old_words"], -1)
        self.change(["work", "memory", "archived", "bf16"], 0)

    def test_pairs(self):
        for k in STATES:
            e = ["outcomes", k, "effects", 8]
            self.change(e+["left"], "R4")
            self.change(e+["by_domain", "math", "fixed"], 99_999)
            self.change(e+["groups", "far", "contribution"], 8.5)
            self.change(e+["simultaneous"], [-5., 5.])
            self.change(["independent", k, "maximum"], 1.e-3)

    def test_decisions(self):
        self.change(["stable_decisions"], not self.data["stable_decisions"])
        for k in STATES:
            self.change(["outcomes", k, "checks", "retains_full"],
                        not self.data["outcomes"][k]["checks"]["retains_full"])


if __name__ == "__main__":
    unittest.main()
