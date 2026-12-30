"""Check the attribution of fixed-weight answer and ordinary-text changes."""

import copy
import unittest

import loop_records as l
from verify import inventory


class TestStateReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = l.load()

    def test_rendered(self):
        l.verify()
        body = l.render(self.data)
        self.assertEqual(inventory(body), (2, 8))
        self.assertIn(r"\(-0.00000031\;[-0.00003165,+0.00003056]\)", body)
        self.assertIn(
            r"One update & 7.015468935 & 7.024885496 & \(-0.00941656\) & 6.46333 & 0.00224",
            body,
        )
        self.assertIn(
            r"Two updates & 7.015437206 & 7.024885184 & \(-0.00944798\) & 6.46336 & 0.00222",
            body,
        )

    def test_text_pin(self):
        pin = l.SOURCES[l.TEXT]
        try:
            l.SOURCES[l.TEXT] = "0" * 64
            with self.assertRaises(ValueError):
                l.load()
        finally:
            l.SOURCES[l.TEXT] = pin

    def test_text_claims_follow_paired_intervals(self):
        for domain, metric, name, bounds in (
            (None, "loss", "two_minus_one", [-1e-5, -1e-7]),
            ("math", "loss", "two_minus_one", [1e-7, 1e-4]),
            (None, "first", "project_minus_bypass", [-1e-5, 0.03]),
        ):
            with self.subTest(domain=domain, metric=metric):
                report = copy.deepcopy(self.data[l.TEXT])
                level = report["results"]["lengths"]["16384"]
                cell = level["domains"][domain] if domain else level["overall"]
                cell[metric]["contrasts"][name]["ci95"] = bounds
                with self.assertRaises(ValueError):
                    l.render_text(report)

    def test_wrong_suffix_denominator_and_context_direction(self):
        report = copy.deepcopy(self.data[l.TEXT])
        level = report["results"]["lengths"]["4096"]["overall"]
        level["tokens"] //= 32
        with self.assertRaises(ValueError):
            l.render_text(report)
        report = copy.deepcopy(self.data[l.TEXT])
        delta = report["results"]["short_minus_full"]["overall"]
        delta["loss"]["contrasts"]["two_minus_one"]["estimate"] *= -1
        with self.assertRaises(ValueError):
            l.render_text(report)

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
