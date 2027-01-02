"""Numerical and lineage checks on the matched development comparison."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

from passage_overlap import BASES, parent, report, verify, wire

HERE = Path(__file__).resolve().parents[1]


class Released(TestCase):
    def setUp(self):
        data = (HERE / "result.json").read_bytes()
        self.assertEqual(sha256(data).hexdigest(), "0fd09a4c312ecf0dcb69c7e31852569b99ed07781f3bb36dafb537119363ea22")
        result = json.loads(data)
        self.assertEqual(wire(result), data)
        self.r = verify.validate(result)
        self.s = self.r["comparison"]

    def test_public_record(self):
        r, s = self.r, self.s
        self.assertEqual(r["source"]["setting"], "mid")
        self.assertEqual(r["source"]["mode"], "development")
        self.assertEqual(s["work"]["prefixes"], 479)
        self.assertEqual(s["work"]["edits"], 7)
        self.assertEqual(report.render(s), (HERE / "TABLES.md").read_text())
        self.assertEqual(s["documents"], 64)
        self.assertEqual(len(s["effects"]), 17)
        self.assertEqual(len(s["losses"]), 18)
        self.assertLess(s["count_error"], 1e-9)
        self.assertTrue(all(x["maximum"] < 1e-9 for x in s["numeric"].values()))

    def test_anchors(self):
        anchors = {v["path"]: v for v in parent()["outcomes"]["mid"]["losses"]}
        levels = {(r["anchor"], r["arm"]): r for r in self.s["losses"]}
        for i, b in enumerate(BASES):
            self.assertEqual(levels[b, "base"]["mean"], anchors[b]["mean"])
            self.assertEqual(levels[b, "base"]["domains"], anchors[b]["domains"])
            for j, (a1, a2) in enumerate(report.PAIRS):
                net = levels[b, a1]["mean"] - levels[b, a2]["mean"]
                self.assertAlmostEqual(net, self.s["effects"][5*i+j]["mean"], places=12)
            self.assertLessEqual(self.s["work"]["stops"][b]["reads"], 16384)

    def test_witness(self):
        alt = deepcopy(self.r)
        alt["witness"]["linked_targets"] = "0"*64
        with self.assertRaises(ValueError):
            verify.validate(alt)
        alt = deepcopy(self.r)
        alt["comparison"]["work"]["edits"] = 0
        with self.assertRaises(ValueError):
            verify.validate(alt)

    def test_decision(self):
        checks = self.s["decisions"]
        self.assertFalse(any(c["selection"] or c["stopped"] for c in checks.values()))
        self.assertEqual({k for k in checks if checks[k]["excluded"]}, {"RA"})
        self.assertEqual(self.s["effects"][5]["wins"], 6)
        self.assertLess(self.s["effects"][10]["simultaneous"][1], 0.)
        self.assertGreater(self.s["effects"][15]["simultaneous"][0], 0.)
        self.assertLess(self.s["effects"][16]["simultaneous"][0], 0.)
        self.assertGreater(self.s["effects"][16]["simultaneous"][1], 0.)
