"""Use only the same public observations used to typeset the appendix."""

from copy import deepcopy
from unittest import TestCase

import four_way
import opening_records as opening
from verify import inventory


class FinalOpening(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = opening.observations()

    def test_table(self):
        opening.verify()
        text = opening.render(self.data)
        self.assertEqual(inventory(text), (1, 9))
        for sentence in ("10B F2 weights", "265,984 tokens", "across packed records",
                         "Slots 2--32", "CPU minus training GPU", "Both lower" if self.data["results"]["native_both_positive"] else "joint criterion failed"):
            with self.subTest(sentence=sentence):
                self.assertIn(sentence, text)

    def test_identity(self):
        for field in ("mean", "targets", "cases", "chain"):
            source = deepcopy(four_way.records())
            files = source[2]
            if field == "chain":
                parent = files["gate_margins/evidence/F2-11778.json"]
            else:
                parent = files["window_gain/evidence/windows-11778.json"]["results"]["constructed"]
                if field == "mean":
                    parent = parent["metrics"]["nll"]["F2_full"]
            parent[field] = 0.0 if field == "mean" else "a"*64
            with self.subTest(field=field), self.assertRaises(ValueError):
                opening.agreement(self.data, source)

    def test_score_control(self):
        for field in ("linear_positive", "native_both_positive", "linear_interpretable"):
            result = deepcopy(self.data)
            result["results"][field] = not result["results"][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                opening.render(result)
