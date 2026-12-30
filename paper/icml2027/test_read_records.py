"""Rebuild the paired comparisons and fail closed on inconsistent panels."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import read_records as rr


class ReadRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = rr.load()

    def setUp(self):
        self.data = deepcopy(self.rows)

    def test_render(self):
        rr.verify()
        self.assertEqual(len(rr.NEW), 4)
        self.assertNotIn(rr.TIED, rr.NEW)

    def test_paired_pin(self):
        with patch.dict(rr.SOURCES, {rr.PAIRED: "a" * 64}):
            with self.assertRaises(ValueError):
                rr.load()

    def test_update_count(self):
        self.data[rr.TIED]["recipe"]["architecture"]["rounds"] = 1
        with self.assertRaises(ValueError):
            rr.sharing(self.data)

    def test_untied_change(self):
        self.data[rr.UNTIED]["recipe"]["architecture"]["tied"] = True
        with self.assertRaises(ValueError):
            rr.sharing(self.data)

    def test_loss_mismatch(self):
        self.data[rr.PAIRED]["language"]["long_nll"]["estimate"] += 0.01
        with self.assertRaises(ValueError):
            rr.sharing(self.data)

    def test_nonfinite_interval(self):
        self.data[rr.PAIRED]["linked"]["learned_exact"]["ci95"][1] = float("inf")
        with self.assertRaises(ValueError):
            rr.sharing(self.data)

    def test_population(self):
        self.data[rr.TEXT]["results"]["overall"]["documents"] -= 1
        with self.assertRaises(ValueError):
            rr.horizon(self.data)

    def test_route_removal(self):
        self.data[rr.TEXT]["results"]["overall"]["counts"]["lost_far_slots"] -= 1
        with self.assertRaises(ValueError):
            rr.horizon(self.data)

    def test_document_conservation(self):
        self.data[rr.TEXT]["results"]["overall"]["contrasts"]["FF_minus_RF"]["wins"] += 1
        with self.assertRaises(ValueError):
            rr.horizon(self.data)

    def test_fallback_order(self):
        self.data[rr.SINGLE]["results"]["column_order"].reverse()
        with self.assertRaises(ValueError):
            rr.single(self.data)

    def test_negative_control(self):
        self.data[rr.SINGLE]["results"]["single"]["removed"]["counts"]["total"][2] = 1
        with self.assertRaises(ValueError):
            rr.single(self.data)

    def test_nomination(self):
        self.data[rr.SINGLE]["source"]["eligible_for_nomination"] = True
        with self.assertRaises(ValueError):
            rr.single(self.data)
