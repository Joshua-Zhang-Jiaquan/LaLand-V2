"""Reconcile every shared result and check that the conditional run stays closed."""
from hashlib import sha256
import json
from math import log
from pathlib import Path
import unittest

from interrupted import report, wire
from interrupted.verify import validate
from prompt_route import eligible

ROOT = Path(__file__).resolve().parents[1]
PIN = "e0c8cd29993d696ec4ff04f92a307c06de5584ca18de78066970e14402d70026"


class Result(unittest.TestCase):
    def setUp(self):
        data = (ROOT/"result.json").read_bytes()
        self.assertEqual(sha256(data).hexdigest(), PIN)
        self.r = validate(json.loads(data))
        self.assertEqual(wire(self.r), data)
        self.c = self.r["comparison"]

    def test_table(self):
        self.assertEqual(report.render(self.c), (ROOT/"TABLES.md").read_text())
        self.assertEqual(self.r["source"]["targets"], 61440)
        self.assertEqual(self.r["overlap"]["own_overlap_histories"], 14)
        self.assertEqual(self.r["overlap"]["donor_overlap_histories"], 0)
        self.assertEqual(self.c["flagged"], 0)
        self.assertEqual(self.r["evidence"]["total_index_bytes"], 240*8213254)

    def test_decisions(self):
        self.assertEqual(self.c["decisions"], dict(distance=False, mechanism=False, advance=False))
        with self.assertRaisesRegex(ValueError, "did not qualify"):
            eligible(ROOT/"result.json", PIN)
        a, b = [p["effects"] for p in self.c["splits"]]
        for key in ("removed", "recent", "exchange"):
            self.assertLess(a[key]["band"][0], 0.)
            self.assertGreater(b[key]["band"][0], 0.)
            self.assertGreater(min(r[key]["trimmed"] for r in (a, b)), 0.)
        for r in (a, b):
            self.assertGreater(r["global"]["band"][0], 0.)
            self.assertEqual(r["global"]["better"], 58)

    def test_costs(self):
        s = self.r["evidence"]
        self.assertEqual(s["pages"], 23*61440)
        self.assertEqual(s["strict_top"], 28251)
        self.assertLess(s["prefix_error"], 3.5e-12)
        self.assertLessEqual(s["excess_recent"], log(2.)+2.e-9)
        self.assertLessEqual(s["excess_alone"], log(46.)+2.e-9)
        levels = self.c["levels"]
        gain = levels["recent"]["mean"]-levels["posterior"]["mean"]
        known = levels["recent"]["mean"]-levels["alone"]["mean"]
        self.assertAlmostEqual(gain/known, .9636687807873436, places=12)
        for row in (*self.c["splits"], self.c):
            for k, e in row["effects"].items():
                self.assertAlmostEqual(row["levels"][k]["mean"] - row["levels"]["posterior"]["mean"],
                                       e["mean"], places=12)
                self.assertAlmostEqual(e["mean"], e["unflagged"], places=12)
