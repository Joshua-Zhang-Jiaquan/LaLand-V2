"""Verify both materialized development reports from paired aggregates."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from passage_read import verify, wire

HERE = Path(__file__).resolve().parents[1]
PINS = {
    "ordinary": "af2a4064b435243f88d0c08d49a13ca563ee469c5d093d3593e15ec4af3d2fe3",
    "packed": "c117713a96db336e942e5177a52b621cfb4836f1afe76ca3feadd65ee378b96e",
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
            delta = comp["levels"][path]["mean"] - comp["levels"]["read"]["mean"]
            self.assertAlmostEqual(effect["mean"], delta, places=12)
            self.assertEqual(sum(effect[k] for k in ("better", "worse", "ties")),
                             result["source"]["pairs"])
        contribution = sum(row["contribution"] for row in e["parts"].values())
        self.assertAlmostEqual(contribution, comp["effects"]["safe"]["mean"], places=12)
        self.assertLess(max(e["maximum"].values()), 7e-15)
        w = e["work"]
        self.assertEqual(w["retrieved"], result["source"]["pairs"] * 512)
        self.assertEqual(w["blocks"], 4 * w["retrieved"])
        self.assertEqual(w["changed"], w["retrieved"])
        self.assertFalse(comp["decisions"]["weighting"])
        return result

    def test_ordinary(self):
        r = self.panel("ordinary")
        c = r["comparison"]
        self.assertTrue(c["decisions"]["advance"])
        self.assertEqual(c["effects"]["safe"]["better"], 77)
        self.assertTrue(all(v > 0 for v in c["effects"]["safe"]["by_domain"].values()))
        for key in ("safe", "rotate", "donor", "recent", "exchange"):
            self.assertGreater(c["effects"][key]["band"][0], 0.)
            self.assertGreater(c["effects"][key]["trimmed"], 0.)
        self.assertLess(r["evidence"]["parts"]["present"]["contribution"], 0.)
        self.assertGreater(r["evidence"]["parts"]["absent"]["contribution"], 0.)

    def test_packed(self):
        r = self.panel("packed")
        c = r["comparison"]
        self.assertFalse(any(c["decisions"].values()))
        self.assertEqual(c["effects"]["safe"]["worse"], 20)
        self.assertLess(c["effects"]["safe"]["band"][1], 0.)
        for key in ("recent", "exchange"):
            self.assertGreater(c["effects"][key]["mean"], 0.)
            self.assertLess(c["effects"][key]["trimmed"], 0.)
        self.assertTrue(all(v["contribution"] < 0. for v in r["evidence"]["parts"].values()))

    def test_cannot_switch_parent(self):
        r = deepcopy(self.panel("packed"))
        r["source"]["panel"] = "ordinary"
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            verify.render(r)
