"""Synthetic counts, effects and hashes. No activation or fit files."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from math import log
from unittest import TestCase
from unittest.mock import patch

from neural_views import table as t

CAPTURE = sha256(b"test transfer").hexdigest()
HEADS = {name: sha256(name.encode()).hexdigest() for name in t.HEADS}


def contrast(left, right):
    d = left-right
    return dict(mean=d, ci95=[d, d], positive=12*int(d > 0), negative=12*int(d < 0),
                near=12*int(abs(d) <= 1e-12))


def score(loss, solved):
    return dict(rows=192, groups=12, sets=48, correct=192 if solved else 96,
                strict=192 if solved else 0, near=0 if solved else 192,
                complete=12 if solved else 0, complete_strict=12 if solved else 0,
                fixed_question=48 if solved else 0, fixed_archive=48 if solved else 0,
                median_abs_margin=1. if solved else 0., nll=loss, accuracy=1. if solved else 0.5,
                name_changes=dict(single=dict(edges=192, changed=192 if solved else 0,
                                               both_correct=192 if solved else 0),
                                  double=dict(edges=96, changed=0, both_correct=96 if solved else 48)))


def fixture():
    data = dict(version=1, capture=CAPTURE, training=t.TRAINING, parent=t.PARENT,
                plan=t.PLAN, primary=["replica", "offset"], rows=1920, fitting_rows=768,
                seed=42, generated=True, training_credit=0, heads=HEADS.copy(),
                checks=dict(singletons=15360, permutations=80), namespaces={})
    for name in t.SETS:
        means = dict(fresh=0.15, common=0.35, split=1.0 if name == "replica" else 0.2,
                     unseen=log(2), distractors=0.15)
        panels, signals = {}, {}
        for view, loss in means.items():
            solved = loss < log(2)
            scores = {h: score(0.8, False) for h in t.HEADS}
            scores["aligned"] = score(loss, solved)
            panels[view] = dict(scores=scores, minus_aligned={
                h: contrast(row["nll"], loss) for h, row in scores.items() if h != "aligned"})
            signals[view] = dict(majority=solved, below_log_two=solved)
        data["namespaces"][name] = dict(
            panels=panels, checks=dict(offset_sensitive=name == "replica", signals=signals),
            aligned_changes={k: contrast(means[a], means[b]) for k, (a, b) in t.CHANGES.items()})
    return data


class TestTable(TestCase):
    def setUp(self):
        self.data = fixture()
        p = patch.object(t, "_frozen", return_value=HEADS)
        p.start()
        self.addCleanup(p.stop)

    def reject(self, key, val):
        data = deepcopy(self.data)
        *parts, leaf = key.split("/")
        obj = data
        for x in parts:
            obj = obj[x]
        obj[leaf] = val
        with self.subTest(key=key), self.assertRaises(ValueError):
            t.verify(data, CAPTURE)

    def test_public_replay(self):
        raw = json.dumps(self.data).encode()
        pin = sha256(raw).hexdigest()
        with patch.object(t.Path, "open", return_value=BytesIO(raw)):
            text = t.report("dummy", pin, CAPTURE)
        for item in (pin, CAPTURE, "registered criterion", "0.65", "-0.15", "12 / 0 / 0",
                     "96 | 0 | no | no", "Pooled pair − aligned", "1,920", "10,000"):
            self.assertIn(item, text)
        self.assertEqual(text.count("| split | pooled pair |"), 4)
        with self.assertRaises(ValueError):
            t.verify(self.data, "f"*64)
        for blob, wrong in ((raw, "0"*64), (b'{"a":1,"a":1}', None)):
            with patch.object(t.Path, "open", return_value=BytesIO(blob)), self.assertRaises(ValueError):
                t.report("dummy", wrong or sha256(blob).hexdigest(), CAPTURE)

    def test_coverage_and_identity(self):
        for key, val in (("version", True), ("rows", 1919), ("training_credit", False),
                         ("generated", 1), ("checks/permutations", 79), ("checks/singletons", 1920),
                         ("heads/cross", HEADS["add"]), ("parent", "0"*64), ("training", CAPTURE),
                         ("primary", ["reused", "offset"]), ("fitting_rows", 1920), ("plan", "1"*64),
                         ("namespaces/reused/panels/extra", {}), ("namespaces/replica/checks", {})):
            self.reject(key, val)

    def test_scores_topology_and_edges(self):
        for key, val in (("sets", 48.), ("correct", 191), ("fixed_archive", 47), ("fixed_question", True),
                         ("accuracy", 0.5), ("near", 111), ("complete_strict", 10), ("nll", float("inf")),
                         ("name_changes/single/edges", 191), ("name_changes/double/changed", 1),
                         ("name_changes/single/both_correct", 190), ("raw", [])):
            self.reject("namespaces/reused/panels/fresh/scores/aligned/"+key, val)
        # Strict wins may exceed greedy wins if another vocabulary token beats both answers.
        r = score(1.2, False)
        r.update(strict=192, complete_strict=12, median_abs_margin=1., near=0)
        t._score(r)

    def test_paired_direction_and_decisions(self):
        for key, val in (("checks/offset_sensitive", 1), ("checks/signals/unseen/majority", True),
                         ("checks/signals/unseen/below_log_two", True),
                         ("aligned_changes/offset/mean", -0.65), ("aligned_changes/offset/near", 12),
                         ("aligned_changes/names/ci95", [2., 1.]), ("aligned_changes/noise/near", 11),
                         ("panels/common/minus_aligned/cross/mean", 0.3),
                         ("panels/split/minus_aligned/pooled_pair/ci95", [float("nan"), 1.]),
                         ("panels/split/minus_aligned/pooled_add/positive", 1)):
            self.reject("namespaces/replica/"+key, val)

    def test_near_sign_overlap_and_interval_endpoints(self):
        t._contrast(contrast(1e-14, 0.), 1e-14, 0.)
        data = self.data
        rep = data["namespaces"]["replica"]
        rep["aligned_changes"]["offset"].update(ci95=[0., 1.], positive=10, negative=2)
        rep["checks"]["offset_sensitive"] = False
        self.assertIn("inconclusive", t.render(data, CAPTURE))
        data["namespaces"]["replica"] = data["namespaces"]["reused"]
        self.assertIn("opposite", t.render(data, CAPTURE))
