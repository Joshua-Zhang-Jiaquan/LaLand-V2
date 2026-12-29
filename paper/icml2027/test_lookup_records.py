"""Checks for the aggregate-only paragraph on selective copying."""

import unittest
import lookup_records as m


class Lookup(unittest.TestCase):
    def test_contents(self):
        m.verify()
        x = m.render(m.load())
        self.assertIn("12.89", x)
        self.assertIn("10.55, 15.43", x)

    def test_reject_unverified_changes(self):
        for path in (
            "source/split",
            "results/totals/linked/lookup_correct_address",
            "results/tasks/span/lookup_exact",
            "results/conditions/original/lookup",
            "results/linked/overall/metrics/exact/contrasts/lookup_minus_affine/estimate",
        ):
            data = m.load()
            x = data
            *keys, key = path.split("/")
            for field in keys:
                x = x[field]
            x[key] = 7
            with self.subTest(path=path), self.assertRaises(ValueError):
                m.render(data)
