"""Generated end-to-end tests with no prompt traces supplied to the inferred paths."""

import unittest

import numpy as np
from numpy.testing import assert_array_equal, assert_allclose

import sketch_local
from sketch_intervention import crop
from sketch_law import predict
from sketch_trial.features import FEATURES, propose
from sketch_trial.projection import Transform, signs
from sketch_trial.tests.test_features import capture, frequency

from prompt_codes import panel


class Prompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = np.random.default_rng(44209)
        cls.w = r.integers(0, 40, 16384, dtype=np.uint32)
        cls.w[-4096:] %= 28
        cls.w[-256:-225] = cls.w[51:82]
        # A repeated prefix followed by a word seen outside the local crop.
        cls.w[49:52] = [3, 1, 38]
        cls.w[-258:-255] = [3, 1, 38]
        cls.h = r.normal(size=(4096, 640)).astype(np.float32)
        z = r.normal(size=(256, 40))
        cls.lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        cls.tr = capture(cls.w, cls.lp)
        cls.t = Transform(np.zeros(64), np.full(64, 25.), frequency())
        cls.heads = {k: r.normal(scale=.25, size=len(FEATURES)) for k in "LSFR"}
        cls.slots = (np.arange(248070, dtype=np.uint32) % 4096).astype(np.uint16)
        cls.table = r.integers(-1200, 1201, (3, 4096, 64), dtype=np.int16)
        cls.args = cls.t, cls.heads, cls.slots, cls.table
        blind = {k: cls.tr[k] for k in sketch_local.FIELDS}
        cls.p = panel.prepare(cls.w, cls.h[-256:], blind, *cls.args)

    def test_prefix_edit_and_no_prompt_argument(self):
        j = 32
        w = self.w.copy()
        w[-256+j:] = (w[-256+j:] + 3) % 40
        h = self.h[-256:].copy()
        h[j+1:] *= -1
        lp = self.lp.copy()
        lp[j+1:] = lp[j+1:, ::-1]
        after = panel.prepare(w, h, capture(w, lp), *self.args)
        self.assertLessEqual(panel.compare(self.p, after, j), 1.e-11)
        with self.assertRaises(ValueError):
            panel.compare(self.p, after, j+1)
        with self.assertRaises(ValueError):
            panel.prepare(self.w, self.h, self.tr, *self.args)
        with self.assertRaises(ValueError):
            self.p.observe(w, capture(w, lp))

    def test_direct_posting_control_and_local_inputs(self):
        x, r = crop(self.w, self.tr)
        p = self.p
        self.assertEqual(p.work["active_codes"], 256)
        self.assertEqual(p.work["shared_bytes"], 2069004)
        assert_array_equal(signs(p.prompt["B"]), np.roll(signs(p.prompt["PS"]), 16, axis=1))
        self.assertGreater(p.work["changed_bits"], 0)
        codes = np.concatenate((p.prompt["PS"], p.active))
        unchanged = propose(x, codes, r, self.t.frequency, "F")
        law = predict(unchanged.batch, self.heads["R"])
        assert_array_equal(law.listed, p.component.forecasts["A"].listed)
        assert_array_equal(law.pred, p.component.forecasts["A"].pred)
        for name, a in p.postings.items():
            self.assertTrue((a < np.arange(3840, 4096)[:, None]).all())
            if name in ("PF", "PR"):
                assert_array_equal(a[:, :64], p.postings["PS"])

    def test_reuse_lexical_and_complete_greedy(self):
        previous = sketch_local.build(self.w, self.h, self.tr, self.t, self.heads)
        for arm, f in (("GL", self.p.forecasts["GL"]), ("LL", self.p.component.forecasts["LL"])):
            original = previous.forecasts[arm]
            for name in ("listed", "residual", "pred", "delta"):
                assert_array_equal(getattr(f, name), getattr(original, name))
        observations = self.p.observe(self.w, self.tr)
        self.assertEqual(tuple(observations), panel.PATHS)
        for key, f in self.p.forecasts.items():
            b = f._batch
            full = self.lp.copy()
            full[b._row, b.words] = b.logp + f.delta + np.log(b._scale)[b._row]
            obs = observations[key]
            assert_array_equal(full.argmax(1), obs.pred)
            loss = np.log(np.exp(full).sum(1)) - full[np.arange(256), self.w[-256:]]
            assert_allclose(loss, obs.nll, rtol=0., atol=3.e-6)

    def test_zero_and_rejection(self):
        blank = {k: np.zeros_like(v) for k, v in self.heads.items()}
        flat = panel.prepare(self.w, self.h[-256:], self.tr, self.t, blank, self.slots, self.table)
        for obs in flat.observe(self.w, self.tr).values():
            assert_allclose(obs.nll, -self.tr["target"], atol=3.e-6, rtol=0.)
        with self.assertRaises(ValueError):
            panel.compare(self.p, self.p, -1)
        with self.assertRaises(ValueError):
            panel.prepare(self.w, self.h[-256:], self.tr, self.t, {}, self.slots, self.table)
