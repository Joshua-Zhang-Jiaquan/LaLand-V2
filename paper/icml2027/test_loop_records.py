"""Test the attribution of fixed-weight answer changes."""

import copy
import unittest

import loop_records as l


class TestStateReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = l.load()

    def test_rendered(self):
        l.verify()

    def test_turnover_cannot_hide_in_equal_margins(self):
        d = copy.deepcopy(self.data)
        t = d["s21-loop-transitions.json"]["groups"]["linked"]["exact"]
        t["two_minus_one"].update(gains=1, losses=1, ties=510)
        with self.assertRaises(ValueError):
            l.render(d)

    def test_removed_key_success(self):
        d = copy.deepcopy(self.data)
        cell = d["s21-loop-generation.json"]["results"]["single"]["removed"]["overall"]
        cell["first"]["arms"]["bypass"]["estimate"] = 1 / 40
        with self.assertRaises(ValueError):
            l.render(d)

    def test_changed_contrast(self):
        d = copy.deepcopy(self.data)
        cell = d["s21-loop-generation.json"]["results"]["linked"]["overall"]
        cell["loss"]["contrasts"]["two_minus_one"]["estimate"] *= -1
        with self.assertRaises(ValueError):
            l.render(d)

    def test_inference_sign(self):
        d = copy.deepcopy(self.data)
        cell = d["s21-loop-generation.json"]["results"]["linked"]["overall"]
        cell["loss"]["contrasts"]["one_minus_project"]["ci95"][0] = 1e-6
        with self.assertRaises(ValueError):
            l.render(d)

    def test_fractional_first(self):
        d = copy.deepcopy(self.data)
        cell = d["s21-loop-generation.json"]["results"]["linked"]["overall"]
        cell["first"]["arms"]["bypass"]["estimate"] += 1 / 1024
        with self.assertRaises(ValueError):
            l.render(d)
