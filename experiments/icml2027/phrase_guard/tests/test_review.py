"""The reported changes are whole-family changes in absolute probability."""

from copy import deepcopy
from unittest import TestCase

from phrase_guard import review


class PublicChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = review.read()

    def test_routing_and_operator_are_different_estimands(self):
        observed = self.doc["changes"]["crowded"]
        self.assertEqual(observed["supplied_direct"]["family_changes"], [45] * 16)
        self.assertEqual(observed["direct_correct"]["family_changes"], [0] * 16)
        self.assertEqual(self.doc["route"]["crowded"]["direct"]["reply_seen"], 0)

    def test_count_and_cost_mutations(self):
        for where, key, value in (
            ("route", "two_correct", 1),
            ("route", "proposals", -1),
            ("known", "two_accepted", 719),
            ("known", "minimum_2", 1),
            ("known", "max_rows", 2),
            ("known", "two_pages", 1439),
            ("known", "max_probes", 12),
            ("known", "one_pages", 2),
            ("known", "one_accepted", False),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = deepcopy(self.doc)
                data[where]["crowded"]["direct"][key] = value
                review.verify(data)

    def test_incorrect_family_and_interval(self):
        for key, value in (("ci95", [0.9, 1.0]), ("count", 719), ("family_changes", [45] * 15)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = deepcopy(self.doc)
                data["changes"]["crowded"]["supplied_direct"][key] = value
                review.verify(data)

    def test_unsupported_is_charged(self):
        data = deepcopy(self.doc)
        data["route"]["neutral"]["missing_rival"]["two_unsupported"] = 0
        with self.assertRaises(ValueError):
            review.verify(data)
