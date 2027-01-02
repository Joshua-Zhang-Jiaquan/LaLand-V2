import unittest

import numpy as np

from query_blend import VIEWS, summarize
from query_blend.recorded import recorded


class Recorded(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(78)
        self.raw = {k: rng.uniform(0., 4., (64, 256)) for k in VIEWS}
        self.hit = {k: rng.random((64, 256)) > .6 for k in VIEWS}
        self.err = np.zeros((2, 64), dtype=np.float64)

    def test_identity(self):
        out, sensitivity = recorded(self.raw, self.hit, self.err)
        self.assertEqual(out, summarize(self.raw, self.hit))
        self.assertTrue(sensitivity["agreement"])
        self.assertEqual(sensitivity["audit"]["negative_count"], 0)

    def test_raw_values_survive(self):
        key = VIEWS[2]
        self.raw[key][2, 13] = -1.e-6
        self.err[0, 2] = 1.5e-6
        with self.assertRaises(ValueError):
            summarize(self.raw, self.hit)
        out, sensitivity = recorded(self.raw, self.hit, self.err)
        self.assertEqual(self.raw[key][2, 13], -1.e-6)
        self.assertEqual(sensitivity["audit"]["negative_count"], 1)
        self.assertAlmostEqual(out["levels"][2]["loss"]["mean"], self.raw[key].mean(), places=14)
        clean = summarize({k: np.maximum(v, 0.) for k, v in self.raw.items()}, self.hit)
        self.assertEqual(out["hit"], clean["hit"])
        self.assertEqual(sensitivity["clipped_loss"], clean["loss"])
        self.assertEqual(sensitivity["clipped_checks"], clean["checks"])

    def test_reject_unexplained(self):
        self.err[1, 2] = 1.5e-6
        self.raw[VIEWS[2]][2, 13] = -1.e-6
        with self.assertRaises(ValueError):
            recorded(self.raw, self.hit, self.err)

    def test_no_coercion(self):
        self.raw[VIEWS[0]] = self.raw[VIEWS[0]].astype(np.float32)
        with self.assertRaises(ValueError):
            recorded(self.raw, self.hit, self.err)
