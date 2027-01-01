from copy import deepcopy
from unittest import TestCase

import numpy as np

from aged_linear import effects, table


class PublicArithmetic(TestCase):
    @classmethod
    def setUpClass(cls):
        ref = np.full((36, 2, 18, 8, 32), 5, dtype=np.float32)
        scores = np.full((36, 2, 2, 4, 2, 8, 32), 5, dtype=np.float32)
        before = effects.measure(scores, ref)
        scores[:, :, 0, 1] -= 0.5
        scores[:3, :, 0, 1, 1, :, 0] -= 1
        scores[:, :, 0, 3] -= 0.25
        cls.record = effects.comparison(before, effects.measure(scores, ref))

    def test_recovers_positive_comparison(self):
        self.assertTrue(all(table.arithmetic(self.record).values()))

    def test_requires_registration(self):
        record = deepcopy(self.record)
        record["criteria"]["positive"]["identity"] = False
        with self.assertRaises(ValueError):
            table.arithmetic(record)

    def test_refuses_drift(self):
        for slot, region, name in (
            ("change", "later", "off.vs_count"),
            ("primary", "first", "live.vs_global"),
            ("earlier", "all", "off.identity"),
        ):
            for field in ("mean", "positive", "domain"):
                with self.subTest(slot=slot, region=region, name=name, field=field):
                    record = deepcopy(self.record)
                    row = record[slot][region][name]
                    if field == "domain":
                        row["by_domain"]["en"] += 0.025
                    else:
                        row[field] += 1
                    with self.assertRaises(ValueError):
                        table.arithmetic(record)
