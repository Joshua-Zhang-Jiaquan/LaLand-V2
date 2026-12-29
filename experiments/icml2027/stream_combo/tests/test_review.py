"""Mutation tests require only the aggregate rehearsal and the repository source."""

from copy import deepcopy
import unittest
from stream_combo import review as r


class Recorded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.load()

    def test_totals(self):
        self.assertEqual(r.verify(self.data), dict(continuous=24, reload=12, switch=10))

    def test_sources(self):
        for field, update in (
            ("device", "cuda"),
            ("hardware_qualified", True),
            ("sources", {}),
            ("previous", "0" * 64),
        ):
            x = deepcopy(self.data)
            x["source"][field] = update
            with self.assertRaisesRegex(ValueError, "implementation"):
                r.verify(x)

    def test_cell_inventory(self):
        for op in ("missing", "duplicate", "switch", "decoder"):
            x = deepcopy(self.data)
            arms = x["cases"][0]["arms"]
            if op == "missing":
                arms.pop()
            elif op == "duplicate":
                arms[2] = arms[0]
            elif op == "switch":
                arms[-1]["restored"] = ["self"]
            else:
                x["cases"][0]["hierarchy"] = False
            with self.assertRaises(ValueError):
                r.verify(x)

    def test_numerical_or_count_changes(self):
        for field, value in (
            ("reference", "0" * 64),
            ("padded_derivatives", 0),
            ("counts", "0" * 64),
            ("routes", {}),
            ("vocabulary", {}),
        ):
            x = deepcopy(self.data)
            x["cases"][1]["arms"][-1]["updates"][1][field] = value
            with self.assertRaises(ValueError):
                r.verify(x)

    def test_derivative_and_visit_independence(self):
        x = deepcopy(self.data)
        v = x["cases"][0]["arms"][-1]["updates"][0]
        self.assertNotEqual(v["vocabulary"]["forward"], v["vocabulary"]["replay"])
        v["padded_derivatives"] += v["vocabulary"]["replay"]
        with self.assertRaisesRegex(ValueError, "derivative"):
            r.verify(x)

    def test_reuse_requires_real_cast(self):
        for value in (0, True, 16):
            x = deepcopy(self.data)
            x["cases"][0]["arms"][2]["updates"][0]["vocabulary"]["casts"] = value
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                r.verify(x)
