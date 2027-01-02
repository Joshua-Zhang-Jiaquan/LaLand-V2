"""Mutations of released aggregates. The private inputs are unnecessary."""

from copy import deepcopy
import unittest

from mixture_transfer import greedy as first
from mixture_followup import greedy as g


BASE = "credit.final vs contextual"
FOLLOW = "credit.final vs follow.final"
TWICE = "credit.final vs credit.initial"


class FollowupGreedy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = g.entries()

    def reject(self, path, value):
        data = deepcopy(self.saved)
        parent = data
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            g.verify(*data)

    def test_release(self):
        r = g.verify(*self.saved)
        self.assertEqual(r["records"]["credit.final"]["right"], 21189)
        self.assertEqual(r["errors"][BASE], dict(rescued=458, lost=253))
        self.assertEqual(r["errors"][FOLLOW], dict(rescued=82, lost=81))
        self.assertTrue(r["accuracy"][BASE]["meets"])
        self.assertFalse(r["accuracy"][TWICE]["meets"])
        self.assertEqual(g.render(), (g.HERE / "GREEDY.md").read_text())

    def test_other_group(self):
        with self.assertRaises(ValueError):
            g.verify(*first.entries())
        with self.assertRaises(ValueError):
            first.verify(*self.saved)
        self.reject((0, "documents"), 64)
        self.reject((0, "source"), first.SOURCE)
        self.reject((1, "inputs"), first.PRIMARY)

    def test_denominators_and_counts(self):
        self.reject((0, "accuracy", BASE, "ties"), 33)
        self.reject((0, "errors", BASE, "lost"), 254)
        self.reject((0, "records", "credit.final", "accuracy"), 21189 / 44031)
        self.reject((0, "accuracy", BASE, "without_best"), .0045)

    def test_domain_integer_grid(self):
        report, fixed = deepcopy(self.saved)
        row = report["accuracy"][BASE]["domains"]
        # Keep the mean and move half a hit from one language to another.
        row["0"] += .5 / 11008
        row["1"] -= .5 / 11008
        with self.assertRaises(ValueError):
            g.verify(report, fixed)

    def test_adjustments_and_reference(self):
        self.reject((0, "accuracy", TWICE, "meets"), True)
        self.reject((0, "accuracy", TWICE, "adjusted"), .02662)
        self.reject((0, "accuracy", FOLLOW, "adjusted"), .99)
        self.reject((1, "loss", BASE, "ci95", 1), .015)
        self.reject((0, "maximum"), 0.)
