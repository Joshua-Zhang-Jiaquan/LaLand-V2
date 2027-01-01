"""Coherence of the stage table and the approximate simultaneous bands."""

from unittest import TestCase
from copy import deepcopy

from verify import inventory
import query_records as q


class QueryTable(TestCase):
    def test_verified(self):
        q.verify()
        text = q.render(q.observations())
        self.assertIn("-0.1000", text)
        self.assertIn("0.0144", text)
        self.assertEqual(inventory(text), (1, len(q.PINS)))

    def test_gain_identity(self):
        data = deepcopy(q.observations())
        data[10882]["ordinary"]["outcomes"]["gain"]["flat"]["mean"] += .003
        with self.assertRaises(ValueError):
            q.render(data)

    def test_jitter(self):
        row = dict(mean=0.9, simultaneous95=[0.0, 0.1])
        with self.assertRaises(ValueError):
            q.band(row)
