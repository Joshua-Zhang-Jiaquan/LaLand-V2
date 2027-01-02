"""Verify both materialized development reports from paired aggregates."""

from copy import deepcopy
from hashlib import sha256
import json
from math import log
from pathlib import Path
import unittest

from passage_trust import verify, wire

HERE = Path(__file__).resolve().parents[1]
PINS = {
    "ordinary": "9f8a26814bbfce57f0a932e5780786d270468d662a125ba632d6168da4a49f4d",
    "packed": "a03fe28bae979d2ee8eb2c94a86e8478841e1ffe71844f2fc00c806efce3c8b3",
}


class Reports(unittest.TestCase):
    def panel(self, name):
        raw = (HERE / (name + ".json")).read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), PINS[name])
        result = json.loads(raw)
        self.assertEqual(wire(result), raw)
        self.assertEqual(result["source"]["panel"], name)
        self.assertEqual(verify.render(result), (HERE / (name + ".md")).read_text())
        comp = result["comparison"]
        e = result["evidence"]
        for path, effect in comp["effects"].items():
            delta = comp["levels"][path]["mean"] - comp["levels"]["guard"]["mean"]
            self.assertAlmostEqual(effect["mean"], delta, places=12)
            self.assertEqual(sum(effect[k] for k in ("better", "worse", "ties")),
                             result["source"]["pairs"])
        contribution = sum(row["contribution"] for row in e["parts"].values())
        self.assertAlmostEqual(contribution, comp["effects"]["safe"]["mean"], places=12)
        self.assertFalse(comp["decisions"]["advance"])
        self.assertTrue(e["efficient"])
        self.assertLessEqual(e["checks"]["guard"]["peak"], log(2.) + 1e-12)
        self.assertLess(e["checks"]["guard"]["maximum"], 1e-12)
        w = e["work"]
        self.assertEqual(w["all"]["reads"], result["source"]["targets"])
        self.assertEqual(w["guard"]["value_tokens"], 512 * w["guard"]["reads"])
        self.assertLess(4 * w["guard"]["reads"], 3 * w["all"]["reads"])
        self.assertLess(comp["effects"]["prior"]["band"][1], 0.)
        return result

    def test_ordinary(self):
        r = self.panel("ordinary")
        c = r["comparison"]
        self.assertEqual([k for k, v in c["decisions"].items() if v], ["distance"])
        self.assertEqual(c["effects"]["safe"]["better"], 66)
        self.assertGreater(c["effects"]["safe"]["band"][0], 0.)
        self.assertLess(c["effects"]["read"]["band"][0], -.002)
        self.assertLess(c["effects"]["rotate"]["band"][0], 0.)
        self.assertEqual(r["evidence"]["work"]["guard"]["reads"], 37243)
        self.assertLess(r["evidence"]["parts"]["present"]["contribution"], 0.)
        self.assertGreater(r["evidence"]["parts"]["absent"]["contribution"], 0.)

    def test_packed(self):
        r = self.panel("packed")
        c = r["comparison"]
        self.assertEqual({k for k, v in c["decisions"].items() if v}, {"budget", "retain"})
        self.assertEqual(c["effects"]["safe"]["worse"], 19)
        self.assertLess(c["effects"]["safe"]["band"][1], 0.)
        self.assertGreater(c["effects"]["read"]["band"][0], 0.)
        self.assertEqual(r["evidence"]["work"]["guard"]["reads"], 3834)
        for key in ("recent", "exchange"):
            self.assertGreater(c["effects"][key]["mean"], 0.)
            self.assertLess(c["effects"][key]["trimmed"], 0.)
        self.assertTrue(all(v["contribution"] < 0. for v in r["evidence"]["parts"].values()))

    def test_cannot_switch_parent(self):
        r = deepcopy(self.panel("packed"))
        r["source"]["panel"] = "ordinary"
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            verify.render(r)

    def test_cannot_overstate_work_saved(self):
        r = deepcopy(self.panel("packed"))
        r["evidence"]["work"]["guard"]["reads"] -= 1
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            verify.render(r)
