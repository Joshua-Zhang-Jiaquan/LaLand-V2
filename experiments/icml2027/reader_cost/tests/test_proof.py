from copy import deepcopy
from unittest import TestCase

from reader_cost import summarize
from reader_cost.tests.test_cost import synthetic
from reader_cost.verify import proof, center


class ClockProof(TestCase):
    def setUp(self):
        self.vals, self.raw = synthetic()
        self.data = dict(
            observed=self.vals,
            measured=self.raw,
            report=summarize(self.vals, self.raw),
            split="synthetic",
            batch=1,
            seed=42,
            threads=1,
            device="cpu",
        )

    def test_agreement(self):
        self.assertEqual(center([1, 2, 6, 12]), 4)
        self.assertEqual(proof(self.data), self.data["report"])

    def test_changed_order_and_incomplete(self):
        for fn in (
            lambda a: a.pop(),
            lambda a: a[0].reverse(),
            lambda a: a[1][1].update(signature="bad"),
        ):
            changed = deepcopy(self.data)
            fn(changed["measured"])
            with self.assertRaises(ValueError):
                proof(changed)

    def test_reject_changed_time(self):
        for code in ("cpu", "wall"):
            changed = deepcopy(self.data)
            changed["measured"][0][0][code][0] += 1
            with self.assertRaises(ValueError):
                proof(changed)

    def test_reject_posthoc_summary(self):
        self.data["report"]["wall"]["pairs"]["D_over_A"]["total"]["median"] = 1
        with self.assertRaises(ValueError):
            proof(self.data)
