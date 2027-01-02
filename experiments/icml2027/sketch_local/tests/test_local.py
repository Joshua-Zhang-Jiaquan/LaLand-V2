"""Generated checks using short neural inputs and a much longer lexical history."""
from copy import deepcopy
import unittest
import numpy as np

from sketch_intervention import crop
from sketch_local import build, compare, pool, PATHS, LOCAL
from sketch_trial.evaluate import evaluate
from sketch_trial.features import FEATURES
from sketch_trial.projection import Transform
from sketch_trial.tests.test_features import capture, frequency

N = 256


class TestJoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(4297)
        words = rng.integers(28, size=16384, dtype=np.uint32)
        words[:12288] = rng.integers(48, size=12288, dtype=np.uint32)
        words[16128:16188] = words[500:560]
        # Prefixes that do not occur in the 4K crop and groups of repeated contexts.
        words[16126:16128] = [13, 7]
        words[498:501] = [13, 7, 42]
        words[16128] = 42
        bank = rng.normal(size=(32, 640)).astype(np.float32)
        states = (bank.view(np.uint32) >> 16).astype(np.uint16)[rng.integers(32, size=4096)]
        z = rng.normal(size=(N, 48))
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        cls.w, cls.h, cls.lp = words, states, lp
        cls.trace = capture(words, lp)
        cls.params = Transform(np.zeros(64), np.ones(64)*25., frequency())
        cls.theta = {k: rng.normal(scale=.3, size=len(FEATURES)) for k in "LSFR"}
        cls.base = build(words, states, cls.trace, cls.params, cls.theta)

    def test_all_local_readers_and_independent_lexical(self):
        w, r = crop(self.w, self.trace)
        local, _ = evaluate(w, self.h, r, self.params, self.theta)
        a, b, work = self.base.observe(self.w, self.trace)
        self.assertEqual(tuple(a), PATHS)
        self.assertEqual(work["projections"], 4096)
        for name in LOCAL:
            obs = local[name[1]][0]
            np.testing.assert_array_equal(a[name], obs.nll)
            np.testing.assert_array_equal(b[name], obs.hit)
        self.assertGreater(float(np.max(np.abs(a["GL"] - a["LL"]))), 1.e-4)
        self.assertGreater(float(np.max(np.abs(a["GR"] - a["LR"]))), 1.e-4)
        total = pool([work]*64)
        self.assertEqual(total["targets"], 16384)
        self.assertEqual(total["projections"], 64*4096)
        self.assertEqual(total["local_bytes"], work["local_bytes"])
        self.assertEqual(total["global_bytes"], work["global_bytes"])
        self.assertLessEqual(total["paths"]["GR"]["max_width"], 143)
        with self.assertRaises(ValueError):
            pool([work]*63)
        bad = deepcopy(work)
        bad["composition"]["GR"]["listed"] += 1
        with self.assertRaises(ValueError):
            pool([work]*63 + [bad])

    def test_no_target_input_and_zero_identity(self):
        blinded = {k: v for k, v in self.trace.items() if k not in ("y", "target")}
        temp = build(self.w, self.h, blinded, self.params, self.theta, verify=False)
        self.assertEqual(compare(self.base, temp, 255), 0.)
        del temp
        weights = {k: np.zeros_like(v) for k, v in self.theta.items()}
        null = build(self.w, self.h, blinded, self.params, weights, verify=False)
        a, b, info = null.observe(self.w, self.trace)
        for key in PATHS:
            np.testing.assert_allclose(a[key], -self.trace["target"], rtol=0., atol=2.e-6)
            np.testing.assert_array_equal(b[key], self.trace["pred"] == self.trace["y"])
            self.assertEqual(info["clipped_loss"][key], 0)

    def test_prefix_and_older_only(self):
        j = 31
        new = self.w.copy()
        new[-N+j:] = (new[-N+j:]+17) % 48
        h = self.h.copy()
        h[-N+j+1:] ^= np.uint16(32768)
        lp = self.lp.copy()
        lp[j+1:] = lp[j+1:, ::-1].copy()
        alt = build(new, h, capture(new, lp), self.params, self.theta, verify=False)
        self.assertLessEqual(compare(self.base, alt, j), 1.e-11)
        with self.assertRaises(ValueError):
            compare(self.base, alt, j+1)
        del alt
        older = self.w.copy()
        older[:-4096] = (older[:-4096]+7) % 48
        alt = build(older, self.h, capture(older, self.lp), self.params, self.theta, verify=False)
        self.assertLessEqual(compare(self.base, alt, 255, local_only=True), 1.e-11)
        with self.assertRaises(ValueError):
            compare(self.base, alt, 255)
        with self.assertRaises(ValueError):
            alt.observe(self.w, self.trace)

    def test_wrong_geometry_and_trace(self):
        for words, states in ((self.w[:-1], self.h), (self.w, self.h[:-1]),
                              (self.w.astype(np.int32), self.h), (self.w, self.h.astype(float))):
            with self.assertRaises(ValueError):
                build(words, states, self.trace, self.params, self.theta)
        with self.assertRaises(ValueError):
            build(self.w, self.h, self.trace, self.params, {"L": self.theta["L"]})
        with self.assertRaises(ValueError):
            build(self.w, self.h, dict(self.trace, fingerprint="wrong"), self.params, self.theta)
        with self.assertRaises(ValueError):
            compare(self.base, self.base, 256)
        with self.assertRaises(ValueError):
            self.base.observe(self.w, dict(self.trace, y=self.trace["y"]+1))


if __name__ == "__main__":
    unittest.main()
