from copy import deepcopy
import unittest
import numpy as np

import query_profile as qp


def inputs(v=0.):
    g = np.random.default_rng(111)
    labels = g.integers(0, 4, (64, 256), dtype=np.uint8)
    x, h = {}, {}
    for a, w in qp.VIEWS:
        x[a, w] = {k: 3.+g.random((64, 256))*v for k in qp.names(w)}
        h[a, w] = {k: g.random((64, 256)) > .5 for k in qp.names(w)}
    return x, h, labels


class TestComparisons(unittest.TestCase):
    def test_known_effect(self):
        x, h, groups = inputs()
        x["single", 4]["native"] -= .2
        x["intact", 16]["native"] -= .3
        r = qp.summarize(x, h, groups)
        self.assertEqual(len(r["effects"]), 12)
        self.assertAlmostEqual(r["effects"][0]["mean"], .2)
        self.assertAlmostEqual(r["effects"][8]["mean"], .5)
        self.assertTrue(all(x["descriptive"] for x in r["effects"]))
        e = r["diagnostics"][4]
        self.assertEqual(e["reader"], "native")
        self.assertAlmostEqual(e["groups"]["far"]["mean"], .3)
        self.assertEqual(e["query"]["wins"], 64)
        self.assertEqual(e["equal"]["ties"], 64)

    def test_paired_counts_and_rejections(self):
        x, h, g = inputs(.1)
        r = qp.summarize(x, h, g)
        self.assertEqual(len(r["losses"]), 27)
        _, details = qp.verify(r)
        for (w, k), row in details.items():
            z = h["single", w][k].sum()-h["F1", w][k].sum()
            self.assertEqual(z, row["equal"]["fixed"]-row["equal"]["broken"])
        d = deepcopy(r)
        d["diagnostics"][0]["groups"]["far"]["contribution"] += .001
        with self.assertRaises(ValueError):
            qp.verify(d)
        d = deepcopy(r)
        d["effects"][-1]["reader"] = "native"
        with self.assertRaises(ValueError):
            qp.verify(d)
        d = deepcopy(r)
        d["diagnostics"][0]["query"]["broken"] += 1
        with self.assertRaises(ValueError):
            qp.verify(d)
        x["single", 4].pop("native")
        with self.assertRaises(ValueError):
            qp.summarize(x, h, g)

    def test_empty_group(self):
        x, h, g = inputs(.05)
        g[:] = 0
        r = qp.summarize(x, h, g)
        for row in r["diagnostics"]:
            self.assertIsNone(row["groups"]["far"]["mean"])
            self.assertEqual(row["groups"]["far"]["targets"], 0)
            self.assertEqual(row["groups"]["far"]["broken"], 0)
        with self.assertRaises(ValueError):
            qp.summarize(x, h, g.astype(np.int64))
