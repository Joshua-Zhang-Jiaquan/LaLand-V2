"""Independent checks of the published count constraints."""

from copy import deepcopy
import json
import unittest

from placement_bound import review as r


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((r.HERE / "evidence.json").read_bytes())["results"]
        cls.ref = json.loads((r.p.HERE / "evidence.json").read_bytes())["results"]["groups"]

    def test_reconciled(self):
        self.assertEqual(r.verify(), self.data["four"]["total"]["levels"])

    def test_wrong_summary(self):
        for field in ("movable", "upper_count", "upper_fraction"):
            changed = deepcopy(self.data)
            changed["two"]["first"]["levels"]["page"][field] += 1
            with self.assertRaises(ValueError):
                r.verify_groups(changed, self.ref)

    def test_impossible_refinement(self):
        changed = deepcopy(self.data)
        cut = changed["two"]["total"]["levels"]
        cut["repeat"] = cut["raw"]
        with self.assertRaisesRegex(ValueError, "refinement"):
            r.verify_groups(changed, self.ref)

    def test_wrong_denominator(self):
        changed = deepcopy(self.data)
        changed["four"]["first"]["rows"] -= 1
        with self.assertRaisesRegex(ValueError, "population"):
            r.verify_groups(changed, self.ref)

    def test_signed_or_fractional_histogram(self):
        for value in (-1, 1.5, True):
            obj = dict(distinct=[value, 1 - value], movable=0, upper_count=1, upper_fraction=0.5)
            with self.assertRaises(ValueError):
                r.margin(obj, 1, 2)

    def test_ceiling_uses_number_of_views(self):
        obj = dict(distinct=[1, 1, 1, 1], movable=3, upper_count=10, upper_fraction=0.625)
        self.assertEqual(r.margin(obj, 4, 4), [4, 3, 2, 1])
        with self.assertRaises(ValueError):
            r.margin(dict(obj, upper_fraction=1), 4, 4)
