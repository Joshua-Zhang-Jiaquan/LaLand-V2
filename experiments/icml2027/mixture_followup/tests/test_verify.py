from pathlib import Path
import unittest

from mixture_followup import ARM, CHOSEN, combined, project, records, validate
from mixture_followup.tables import render


class Followup(unittest.TestCase):
    def test_separate_then_combine(self):
        first, later = validate(*records())
        full = combined(first, later)
        key = ARM+" vs contextual"
        values = full["effects"][key]
        self.assertEqual((values["wins"], values["losses"], values["ties"]), (202, 34, 0))
        self.assertEqual(full["n"], 236)
        self.assertNotIn("ci95", values)
        self.assertNotIn("adjusted", values)
        self.assertAlmostEqual(full["means"][ARM], 2.765944106702534, 12)
        self.assertAlmostEqual(values["mean"], .01452802129830, 12)
        self.assertTrue(all(v > 0. for v in values["domains"].values()))
        self.assertAlmostEqual(later["loss"][key]["mean"], .0131468877726, 12)
        self.assertTrue(later["loss"][key]["meets"])
        self.assertFalse(later["loss"][ARM+" vs plain.final"]["meets"])

    def test_cannot_change_fit_or_selection(self):
        for field, value in (("selection", "0"*64), ("signature", ""), ("histories", 64),
                             ("chosen", "credit.final.constant3"), ("group", "test")):
            r, f, p = records()
            r[field] = value
            with self.assertRaises(ValueError):
                validate(r, f, p)

    def test_pooled_reference(self):
        for field in ("code", "pin", "archive", "model"):
            r, f, p = records()
            p[field] = "a"*64
            with self.assertRaises(ValueError):
                validate(r, f, p)
        r, f, p = records()
        p["nll"]["native"] += .00001
        with self.assertRaises(ValueError):
            validate(r, f, p)
        with self.assertRaises(ValueError):
            project(b"{}")

    def test_dragging_one_domain_does_not_pass(self):
        r, f, p = records()
        x = r["comparisons"]["credit.final.sparse vs credit.initial.sparse"]["domains"]
        x["0"] += 1.e-3
        x["1"] -= 1.e-3
        with self.assertRaises(ValueError):
            validate(r, f, p)

    def test_multiplicity(self):
        for field in ("holm", "adjusted", "p", "wins"):
            r, f, p = records()
            x = r["comparisons"][CHOSEN+" vs contextual"]
            x[field] += 1
            with self.assertRaises(ValueError):
                validate(r, f, p)

    def test_separate_families(self):
        r, f, p = records()
        x = r["comparisons"][CHOSEN+" vs contextual"]
        y = f["loss"][ARM+" vs contextual"]
        self.assertNotEqual(x["adjusted"], y["adjusted"])
        y["ci95"][0] -= 1.e-6
        with self.assertRaisesRegex(ValueError, "unadjusted"):
            validate(r, f, p)

    def test_exact_projection(self):
        source = Path(__file__).resolve().parents[1] / "TABLES.md"
        self.assertEqual(render(), source.read_text())
        self.assertIn("0.464%", render())
