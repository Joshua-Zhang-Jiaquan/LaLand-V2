"""Check the public tables without a model or a private training history."""

from copy import deepcopy
import unittest
from interval_copy import table

PIN = "a661a7686681ce992db0d502e693c49cfe7f8b9154d283ac157bf9d1924cd8bd"
GEN = "d916c2c62bb875ee130fccd3bce3884da267458394e7cc25abcc7b5b3d4739fa"


class Public(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = table.read(table.HERE / "comparison.json", PIN)

    def test_archive(self):
        text = "\n".join(table.render(PIN, GEN)) + "\n"
        self.assertEqual(text, (table.HERE / "TABLES.md").read_text())
        with self.assertRaises(ValueError):
            list(table.render("0" * 64, GEN))

    def test_impossible_summary(self):
        def no_pairs(g):
            g["primary"]["capped.exchange"].update(
                positive=0,
                negative=0,
                ties=36,
                ci95=[1, 2],
                mean=0,
                by_domain=dict(en=0, math=0),
            )

        for change in (
            no_pairs,
            lambda g: g["primary_counts"]["capped"].update(max_exchanged=-1),
            lambda g: g["primary_counts"]["guarded"].update(regressions=43),
            lambda g: g["primary"]["guarded.exchange"].update(ci95=[0, 2]),
            lambda g: g["primary_counts"]["active.exchanged"].update(recipients=3),
            lambda g: g["change"]["full_budget.reduction"].update(mean=-3),
        ):
            with self.subTest(change=change):
                d = deepcopy(self.report)
                change(d["results"]["neural65"])
                with self.assertRaises(ValueError):
                    table.audit(d)

    def test_reference_and_decisions(self):
        for field in ("eligible_for_selection", "design", "source", "code", "ordered"):
            with self.subTest(field=field):
                d = deepcopy(self.report)
                d[field] = True
                with self.assertRaises(ValueError):
                    table.audit(d)
        d = deepcopy(self.report)
        d["results"]["decision"]["clipping_advantage"] = True
        with self.assertRaises(ValueError):
            table.audit(d)

    def test_greedy(self):
        d = table.read(table.HERE / "greedy-10882.json", GEN)
        d["results"][1]["greedy_mismatches"] = 1
        with self.assertRaises(ValueError):
            table.greedy(d)
