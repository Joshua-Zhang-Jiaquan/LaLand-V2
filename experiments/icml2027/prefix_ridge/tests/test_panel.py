import unittest

import numpy as np

from prefix_ridge import panel, scoring
from sketch_prefix import mutate
from sketch_trial.projection import Transform
from sketch_trial.tests.test_features import capture, fixture, frequency


class SyntheticPanel(unittest.TestCase):
    def test_before_and_after_edit(self):
        rng = np.random.default_rng(42)
        words, _, lp = fixture(16384)
        native = capture(words, lp)
        h = rng.standard_normal((16384, 640), dtype=np.float32)
        state = (h.view(np.uint32) >> 16).astype(np.uint16)
        del h
        transform = Transform(np.zeros(64), np.full(64, 22.), frequency())
        frozen = transform, rng.normal(0., .12, 40), rng.normal(0., .07, 1168)
        params = {k: rng.normal(0., .23, scoring.DIM) for k in scoring.ARMS}
        i = 126
        orig = panel.prepare(words, state, native, *frozen, check=i)
        changed = panel.prepare(*mutate(words, state, native, i), *frozen, check=i)
        a, b = orig.forecasts(params), changed.forecasts(params)
        self.assertEqual(set(a), set("ODKTEAP"))
        self.assertLess(max(orig.discrepancies.values()), 1.e-10)
        self.assertEqual(set(orig.allocated), {"full_prefix", "short_prefix"})
        n = orig.proposal.batch.ptr[i+1]
        self.assertGreater(np.count_nonzero(a["T"].delta - a["A"].delta), 0)
        self.assertGreater(np.count_nonzero(a["T"].delta - a["P"].delta), 0)
        for k, f in a.items():
            self.assertIs(f._batch, orig.proposal.batch)
            np.testing.assert_array_equal(f.pred[:i+1], b[k].pred[:i+1])
            np.testing.assert_allclose(f.listed[:n], b[k].listed[:n], atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(f.residual[:i+1], b[k].residual[:i+1], atol=1.e-12, rtol=0.)
            s = f.observe(native["y"], native["target"])
            self.assertEqual(s.nll.shape, (256,))
            self.assertTrue(np.isfinite(s.nll).all())
        # A zero tilt must recover O, including on the two interventions.
        zeros = orig.forecasts({k: np.zeros_like(v) for k, v in params.items()})
        for f in zeros.values():
            np.testing.assert_array_equal(f.pred, a["O"].pred)
            np.testing.assert_allclose(f.listed, a["O"].listed, atol=1.e-12, rtol=0.)
