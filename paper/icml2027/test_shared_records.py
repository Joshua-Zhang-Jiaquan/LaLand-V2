"""Public, case-free evidence consistency checks for the paired reader appendix."""

import unittest
from copy import deepcopy

import shared_records as s


class ReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = s.read()

    def test_build(self):
        text = s.verify()
        self.assertEqual(text.count(r"\begin{table}"), 1)
        self.assertIn("28.125", text)
        self.assertIn("0.04191", text)

    def test_changes(self):
        values = s.paired(*self.records.values())
        self.assertEqual(values["RESTORED"] + values["INDIRECT"], 144)
        self.assertEqual(values["ROUTE_COUNT"], 164)
        self.assertEqual((values["POSTS"], values["FREQUENCIES"]), ("21,484", "4,781"))

    def mutate(self, fn):
        items = deepcopy(self.records)
        fn(*items.values())
        with self.assertRaises(ValueError):
            s.build(items)

    def test_no_double_search(self):
        self.mutate(lambda p, t, c: p["work"]["protected"]["linked"].update(index_queries=1024))

    def test_ordered_tasks(self):
        self.mutate(lambda p, t, c: t["correctness"]["span"].update({"11111": 96, "11110": 1}))

    def test_historical_gap(self):
        self.mutate(
            lambda p, t, c: p["historical"]["linked"]["overall"]["metrics"]["exact"].update(
                estimate=1
            )
        )

    def test_decision(self):
        self.mutate(lambda p, t, c: c["results"]["conditions"]["latest"].update(accepted=1))

    def test_effect(self):
        self.mutate(
            lambda p, t, c: p["results"]["linked"]["overall"]["metrics"]["exact"]["contrasts"][
                "interaction"
            ].update(estimate=0.25)
        )

    def test_design(self):
        self.mutate(lambda p, t, c: p.update(draws=100))

    def test_only_original_confirmation(self):
        self.mutate(lambda p, t, c: c.update(eligible_for_nomination=True))
