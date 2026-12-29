"""Independent checks and negative cases for the anonymous CPU appendix."""

from pathlib import Path
import tempfile
import unittest

import operator_records as art


class OperatorAppendix(unittest.TestCase):
    def setUp(self):
        self.data = art.read()
        self.s, self.a, self.b, self.res, self.stage, self.ops, self.single = self.data.values()

    def test_text(self):
        self.assertEqual(art.verify(), art.build(self.data))
        self.assertEqual(art.verify().count(" & "), 20)
        self.assertNotIn("github.com", art.verify())

    def test_stress(self):
        result = art.numerical(self.s)
        self.assertEqual((result["ALARMS"], result["CASES"]), (23, 47))
        self.assertEqual((result["MASS"], result["EXACT"], result["ZERO"]), (24, 24, 0))
        self.assertIn("Subtraction & 1,280", result["ERROR_ROWS"])
        self.assertIn("Selective & 0", result["ERROR_ROWS"])
        self.s["counterexample"]["alarm"] = True
        with self.assertRaises(ValueError):
            art.build(self.data)

    def test_timing_ratios(self):
        for run, expected in [
            (self.a, ("0.595", "1.208", "1.550", "2.861")),
            (self.b, ("0.583", "1.196", "1.555", "2.764")),
        ]:
            r = art.timing(run)
            self.assertEqual(tuple(r[k] for k in ("SP", "SN", "FP", "FN")), expected)
            self.assertEqual((r["ROUTES"], r["REPAIRS"], r["CALLS"]), (24, 12, "1,920"))
        self.b["cases"][0]["checks"]["batch"]["ms"][0][2] += 0.5
        with self.assertRaises(ValueError):
            art.build(self.data)

    def test_traffic(self):
        counts = art.caches(self.res, self.stage)
        self.assertEqual(
            (counts["BEFORE"], counts["AFTER"], counts["PROMPT"]), ("1,536", 48, "1,064")
        )
        self.assertEqual((counts["SAVE"], counts["DENSE"]), ("24,832", "7.965"))
        self.stage["rows"][-1]["trajectory"] = "0" * 64
        with self.assertRaises(ValueError):
            art.build(self.data)

    def test_writes(self):
        x = art.shared(self.ops, self.single)
        self.assertEqual(x, dict(N=20, PENALTY=128, SMALL=16, LARGE=144, EXTRA=128, TOTAL=19.625))
        self.single["rows"][0]["state"] = "0" * 64
        with self.assertRaises(ValueError):
            art.build(self.data)

    def test_scope(self):
        self.res["approved"] = True
        with self.assertRaises(ValueError):
            art.build(self.data)

    def test_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / next(iter(art.SOURCES))
            p.parent.mkdir(parents=True)
            p.write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed measurement"):
                art.read(Path(tmp))
