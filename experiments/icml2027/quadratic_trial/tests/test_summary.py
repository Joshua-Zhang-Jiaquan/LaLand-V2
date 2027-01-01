"""Test controls with public anchors. No training examples, GPU or checkpoint."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

from quadratic_trial import summary, table
from quadratic_trial.config import CONTROL, PARAMETERS, STUDIES, VIEWS, conditions, protocol


class Study(TestCase):
    def test_control(self):
        parent = summary.original()
        self.assertEqual(parent["fits"]["P2-native"]["index"], CONTROL)
        self.assertEqual([len(list(conditions("P2", k))) for k in STUDIES], [7, 8, 9])
        for k in STUDIES:
            self.assertEqual(protocol("P2", k)["initial"], parent["fits"]["P2-native"]["start"])
            with self.assertRaises(ValueError):
                protocol("P1", k)

    def test_both_contrasts_and_whole_layout_required(self):
        contrasts = {k: dict(ci95=[1., 2.], extra_complete=1) for k in STUDIES[:2]}
        for key in STUDIES[:2]:
            for which in ("ci95", "extra_complete"):
                x = deepcopy(contrasts)
                make = lambda: summary.decision(dict(split=dict(versus_distance=x)))
                self.assertTrue(make()["passed"])
                x[key][which] = [0., 2.] if which == "ci95" else 0
                self.assertFalse(make()["passed"])

    def test_training(self):
        def sha(k):
            return sha256(k.encode()).hexdigest()
        state = dict(recipe=protocol("P2", "additive"), parameters=58851+PARAMETERS,
                     extra=PARAMETERS, start=sha("start"), end=sha("end"), weights=sha("weights"),
                     training=dict(losses=[1.5]*192, norms=[1.125]*192, misses=0))
        info = summary.fitted(state, "P2", "additive")
        self.assertEqual(info["clipped"],192)
        self.assertEqual(info["mean_nll_32"],[1.5]*6)
        with self.assertRaises(ValueError):
            summary.fitted(state,"P2","distance")
        with self.assertRaises(ValueError):
            summary.fitted(dict(state, extra=0),"P2","additive")

    def test_public_release(self):
        folder = Path(__file__).resolve().parents[1]
        raw = (folder / "result.json").read_bytes()
        d = json.loads(raw)
        self.assertEqual(table.render(d)+"\n", (folder/"TABLES.md").read_text())
        for kind in ("control", "verdict", "extra", "hits", "row", "missing", "shared"):
            changed = deepcopy(d)
            if kind == "control":
                changed["views"]["fresh"]["scores"]["native"]["nll"] += .01
            if kind == "verdict":
                changed["test"]["passed"] = not changed["test"]["passed"]
            if kind == "extra":
                changed["fits"]["additive"]["extra"] -= 1
            if kind == "hits":
                changed["views"]["unseen"]["scores"]["distance"]["hits"] -= 1
            if kind == "row":
                changed["fixed"]["distance"]["additive"]["minus_intact"]["mean"] += 1.
            if kind == "missing":
                del changed["views"][VIEWS[-1]]
            if kind == "shared":
                changed["fits"]["distance"]["start"] = "a"*64
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                table.verify(changed)
