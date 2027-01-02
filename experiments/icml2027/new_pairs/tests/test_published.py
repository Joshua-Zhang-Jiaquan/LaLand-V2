"""Check both families, exposure and signs without distributing source arrays."""

import json
from math import fsum, isclose
from pathlib import Path
from unittest import TestCase

from new_pairs import report, validate
from vote_state import stamp, wire

HERE = Path(__file__).resolve().parents[1]


class TestAggregate(TestCase):
    def test_published(self):
        data = (HERE/"result.json").read_bytes()
        self.assertEqual(stamp(HERE/"result.json"), "c5f0cb1502ad487bccbf931a79c44f6dfba8d5a35792e063975abbd536c28b4c")
        p = validate(json.loads(data))
        self.assertEqual(wire(p), data)
        self.assertEqual((HERE/"TABLES.md").read_text(), report.render(p))
        for label, arms in (("state", report.STATE), ("copy", report.COPY)):
            s = p[label]
            for k in arms[1:]:
                expected = s["levels"][k]["mean"] - s["levels"][arms[0]]["mean"]
                delta = [part["effects"][k]["mean"] for part in s["splits"]]
                self.assertTrue(isclose(expected, fsum(delta)/2, abs_tol=1.e-13))
        w = p["work"]
        self.assertEqual(w["strict_repeat"], 0)
        self.assertLessEqual(w["on_repeat"], 1.e-12)
        self.assertLessEqual(w["peak_bytes"], 4_769_548)
        self.assertEqual(sum(w["lengths"]), 61440)
        self.assertEqual(p["copy"]["decisions"]["copy_distance"], False)
        self.assertEqual(p["state"]["decisions"]["increment"], False)
        self.assertEqual(p["state"]["decisions"]["state_distance"], False)
        w["strict_repeat"] = 1
        with self.assertRaises(ValueError):
            validate(p)
