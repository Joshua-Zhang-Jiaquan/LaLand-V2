"""Reconcile the frequency insert and reject altered scope, contrasts and outcomes."""

from copy import deepcopy
import unittest

import frequency_records as f


class FrequencyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = f.read()

    def mutate(self, fn):
        records = deepcopy(self.records)
        a, b = records["prefix_counts"], records["guarded_counts"]
        fn(a, b, b["results"]["first"], b["results"]["second"])
        with self.assertRaises(ValueError):
            f.build(records)

    def test_rendered(self):
        text = f.verify()
        self.assertEqual(text.count(r"\begin{table}"), 1)
        self.assertEqual(text.count(r"\\"), 4)
        self.assertIn(r"\begin{tabular*}{\linewidth}", text)
        self.assertIn("8.421860 & 8.420121", text)
        self.assertIn("--- & 1,693", text)
        self.assertIn("-1.479,-1.144", text)
        self.assertIn("-1.628,-1.165", text)
        self.assertNotIn("github", text.lower())
        self.assertNotIn(r"\tiny", text)

    def test_unguarded_effects(self):
        prior = self.records["prefix_counts"]
        self.assertEqual(f.linked(prior["linked"], False, 64302), 7)
        results = self.records["guarded_counts"]["results"]
        first, second = results["first"], results["second"]
        self.assertEqual(f.linked(first["linked"], True, 64234), 36)
        self.assertEqual(f.linked(second["linked"], True, 64286), 0)
        self.assertEqual([f.restorations(p) for p in [first, second]], [155, 183])

    def test_scope_and_source(self):
        self.mutate(lambda a, b, x, y: b["source"].update(neural_checkpoint=True))
        self.mutate(lambda a, b, x, y: a["source"].update(split="development"))
        self.mutate(lambda a, b, x, y: b["source"].update(original_result="0" * 64))
        self.mutate(lambda a, b, x, y: b["source"].update(gate="0" * 64))

    def test_disjointness(self):
        self.mutate(lambda a, b, x, y: b["inventory"]["shared"]["out_vs_second"].update(doc=1))

    def test_exponents(self):
        self.mutate(lambda a, b, x, y: b["source"].update(theta=0))
        self.mutate(lambda a, b, x, y: a["fit"]["fitted"].update(shuffle=-1))

    def test_grid_minimum(self):
        def change_fit(a, b, x, y):
            row = a["fit"]["metrics"]["counts_3"]
            row["active"] += 1
            row["all"] += 1 / 8

        self.mutate(change_fit)

    def test_identical_control(self):
        self.mutate(
            lambda a, b, x, y: a["ordinary"]["paired"]["shuffle"].update(lower_loss=1355)
        )

    def test_pooled_mean(self):
        self.mutate(lambda a, b, x, y: x["ordinary"]["scores"]["raw"].update(all=8.52))
        self.mutate(lambda a, b, x, y: y["ordinary"]["scores"]["guarded"].update(inactive=8.1))
        self.mutate(lambda a, b, x, y: y["ordinary"].update(inactive=0))

    def test_pair_direction(self):
        self.mutate(lambda a, b, x, y: y["ordinary"]["paired"]["shuffle"].update(change=0))

    def test_uncertainty(self):
        for limits in [[-0.002, 0], [-0.0005, -0.0001], [float("-inf"), -0.001]]:
            with self.subTest(limits=limits):
                self.mutate(
                    lambda a, b, x, y: x["ordinary"]["paired"]["native"].update(
                        interval95=limits
                    )
                )
        self.mutate(lambda a, b, x, y: y["ordinary"].update(draws=999))

    def test_majority(self):
        self.mutate(lambda a, b, x, y: x["ordinary"]["paired"]["native"].update(higher_loss=3))

    def test_decision_equality(self):
        self.mutate(
            lambda a, b, x, y: x["linked"]["all"]["scores"]["guarded"].update(accepted_wrong=6)
        )
        self.mutate(
            lambda a, b, x, y: y["linked"]["first"]["vs_native"]["shuffle"].update(wins=1)
        )

    def test_losses_by_task(self):
        self.mutate(
            lambda a, b, x, y: x["linked"]["tasks"]["related"]["vs_native"]["raw"].update(
                losses=0
            )
        )

    def test_all_slots(self):
        self.mutate(lambda a, b, x, y: x["linked"].update(slots=x["linked"]["labels"]))
        self.mutate(lambda a, b, x, y: y["ordinary"]["reverts"].update(guarded=98305))
