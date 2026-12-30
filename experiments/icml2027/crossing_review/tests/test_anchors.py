"""Recompute the clock estimates and audit the fixed 24-screen snapshot."""

from copy import deepcopy
import json
import unittest
from crossing_review import anchors as a

PIN = "23a4d01a9f3eafcd9ed7f870104f873584cc33da5b15fbf85931a442763e153c"
PATH = a.ROOT / "results/icml2027/qualification/clocks-dec30-24.json"


class Anchors(unittest.TestCase):
    def test_grid_estimator(self):
        hours = []
        for j in range(1, 513):
            ordinary = 0.125 if j >= 21 else 0.5
            extra = {
                128: 0.875,
                256: 0.5,
                384: 0.75,
                512: 1.5,
                129: 0.25,
                257: 0.375,
                385: 0.125,
            }.get(j, 0.0)
            hours.append((hours[-1] if hours else 0.0) + ordinary + extra)
        self.assertEqual(
            a.timing(hours), dict(ordinary=0.125, evaluation=0.625, save=0.25, final=1.5)
        )
        with self.assertRaises(ValueError):
            a.timing(hours[:-1])

    def test_controlled_report(self):
        raw = PATH.read_bytes()
        self.assertEqual(a.sha(raw), PIN)
        rows = json.loads(raw)["rows"]
        panel = a.build(rows)
        self.assertEqual(a.canonical(panel), raw)
        self.assertEqual([v["count"] for v in panel["median_wall_seconds"].values()], [4, 14])
        self.assertEqual([r["name"][:3] for r in rows if r["teacher_hours"]], ["s23", "s24"])
        with self.assertRaises(ValueError):
            a.build(rows + rows[:1])
        for key, value in (("teacher_hours", 99), ("report", "a" * 64), ("name", "../bad")):
            altered = deepcopy(rows)
            altered[0][key] = value
            with self.assertRaises(ValueError):
                a.build(altered)
