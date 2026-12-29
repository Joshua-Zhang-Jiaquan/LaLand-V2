"""Reconcile the diagnostic with its generated and trained inputs."""

import unittest
from copy import deepcopy
import value_records as v


class ValueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = v.read()

    def test_counts(self):
        generated, a, b, trained = self.records.values()
        self.assertEqual(
            v.panel(generated),
            dict(
                ARTIFICIAL=216,
                FAULTS=51,
                REPAIRED=51,
                ALREADY=61,
                RETAINED=10,
                CAUGHT=0,
                POSITIVE=36,
                RETAINED_CASES=72,
            ),
        )
        self.assertEqual((v.timing(a), v.timing(b)), ("4.5", "5.0"))
        actual = v.trained(trained)
        self.assertEqual((actual["ALL"], actual["NONEMPTY"]), (5120, 5088))
        self.assertEqual(actual["ALARMS"], 9)
        self.assertEqual(actual["SWITCH"], 17)
        self.assertEqual(actual["OVER"], 0)
        self.assertEqual(v.verify().count(r"\begin{table}"), 1)

    def mutate(self, fn):
        items = deepcopy(self.records)
        fn(*items.values())
        with self.assertRaises(ValueError):
            v.build(items)

    def test_not_training(self):
        self.mutate(lambda x, a, b, t: t["source"].update(training=True))

    def test_precise_checkpoint(self):
        self.mutate(lambda x, a, b, t: t["source"].update(checkpoint="0" * 64))

    def test_workload(self):
        self.mutate(lambda x, a, b, t: a["cases"][2]["work"]["guarded"].update(repairs=40))

    def test_missing_synthetic(self):
        self.mutate(lambda x, a, b, t: x["examples"].pop())

    def test_panel(self):
        self.mutate(
            lambda x, a, b, t: t["results"]["16384"]["banks"]["packed"]["counts"].update(
                queries=500
            )
        )

    def test_denominator(self):
        self.mutate(
            lambda x, a, b, t: t["results"]["4096"]["banks"]["native"]["errors"][
                "normalized_value"
            ].update(n=63)
        )

    def test_pair_identity(self):
        self.mutate(lambda x, a, b, t: t["results"]["4096"]["routes"].update(first_page_changes=1))

    def test_reason(self):
        self.mutate(
            lambda x, a, b, t: t["results"]["4096"]["banks"]["packed"]["counts"].update(
                selected_alarm=1
            )
        )

    def test_summary(self):
        self.mutate(
            lambda x, a, b, t: t["results"]["4096"]["banks"]["native"]["errors"][
                "mass_relative"
            ].update(median=2)
        )
