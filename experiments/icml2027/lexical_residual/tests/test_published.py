"""Check the continuity of both lexical fits and the previous score controls."""

from hashlib import sha256
import json
from pathlib import Path
import unittest

from lexical_residual import ARMS, FOLDS, opposite, report

HERE = Path(__file__).resolve().parents[1]
PRIOR = HERE.parent / "prompt_codes"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Published(unittest.TestCase):
    def setUp(self):
        self.d = json.loads((HERE / "result.json").read_bytes())
        self.r = self.d["registration"]
        self.f = json.loads((HERE / "registration.json").read_bytes())
        self.v = json.loads((HERE / "training-validation.json").read_bytes())

    def test_inputs(self):
        self.assertEqual(digest(HERE / "result.json"), "929217a6be33c45c0801243e740e25496ad7d774685fca2700816fc37f297e82")
        self.assertEqual(digest(HERE / "registration.json"), self.r["registration"])
        self.assertEqual(digest(HERE / "training-validation.json"), self.r["validation"])
        self.assertEqual(self.v["binding"]["registration"], self.r["registration"])
        self.assertEqual(self.r["previous"], digest(PRIOR / "result.json"))
        source = self.f["binding"]["source"]["binding"]
        self.assertEqual(source["table"], digest(PRIOR / "registration.json"))
        self.assertEqual(source["release"], self.r["release"])
        self.assertEqual(self.r["release"], "6107206af17695f512871a712f20f1ec8e263ef3d974730b819f7ae79b389698")
        self.assertEqual((source["training_neural"], self.r["neural"]), (16384, 4096))
        self.assertEqual((self.r["seed"], self.r["step"]), (42, 11778))

    def test_fitting(self):
        folds = self.f["binding"]["source"]["folds"]
        self.assertEqual(set(folds), set(FOLDS))
        for k, f in folds.items():
            self.assertEqual(f["rows"], len(FOLDS[k]))
            self.assertEqual(f["positions"], 24576)
            self.assertTrue(all(i not in FOLDS[opposite(i)] for i in FOLDS[k]))
        n = sum(x["candidates"] for x in folds.values())
        self.assertEqual(n, 878241)
        self.assertEqual(set(self.f["fits"]), set(ARMS))
        for k, fit in self.f["fits"].items():
            self.assertEqual(fit["coefficients"], self.r["adjustments"][k])
            self.assertEqual((fit["parameters"], fit["candidates"]), (6, n))
            self.assertLess(fit["infinity_norm"], 1e-6)
        self.assertEqual(self.v["levels"]["GL"]["hits"], 4645)
        self.assertEqual(self.v["levels"]["A"]["hits"], 4650)

    def test_common_controls_only(self):
        old = json.loads((PRIOR / "result.json").read_bytes())
        self.assertEqual(old["proof"], self.r["controls"])
        for k in ("panel_digest", "linked_targets"):
            self.assertEqual(old[k], self.d[k])
        old_levels = {x["path"]: x for x in old["comparison"]["losses"]}
        levels = {x["path"]: x for x in self.d["comparison"]["losses"]}
        shared = {k for k in set(levels) & set(old_levels) if levels[k] == old_levels[k]}
        self.assertEqual(shared, {"GL", "GS", "PS"})

    def test_decisions(self):
        c = self.d["comparison"]
        self.assertEqual(report.render(c), (HERE / "TABLES.md").read_text())
        self.assertEqual({k for k, v in c["checks"].items() if v}, {"excluded"})
        self.assertGreater(c["effects"][0]["simultaneous"][0], 0.)
        self.assertLess(c["effects"][0]["simultaneous"][1], .010)
        self.assertLess(c["effects"][1]["simultaneous"][1], 0.)
        self.assertEqual(len(c["effects"]), 8)
        self.assertLess(self.d["independent"]["maximum"], 1e-12)
        self.assertEqual((self.d["probes"]["edits"], self.d["probes"]["predictions"]), (70, 7050))
        self.assertEqual(self.d["probes"]["maximum"], 0.)
        for w in (self.d["work"], self.v["work"], self.f["binding"]["work"]):
            self.assertLessEqual(w["indices"], 32 * w["positions"])
            self.assertLessEqual(w["maximum"], 1e-12)
        self.assertEqual(self.d["work"]["changes"]["A"], 309)
