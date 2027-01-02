"""Generated only. The targets used for evaluation never enter a prediction."""
from math import exp, fsum, log
from unittest import TestCase

import numpy as np

from backoff_state import EMPTY
from calibrated_cache import State
from interrupted.mix import Trust
from interrupted.product import product


def pages(step, size=23):
    return tuple(State(step=step).predict(((12, i, 5),), EMPTY, 32)
                 for i in range(size+1))


class TestTrust(TestCase):
    def test_complete_distribution(self):
        f = pages(0)
        t = Trust.start()
        p = t.predict(f)
        self.assertEqual(len(p.atoms), 24)
        native = np.full(40, .025)
        actual = [exp(-p.loss(i, -log(v))) for i, v in enumerate(native)]
        self.assertAlmostEqual(fsum(actual), 1., places=14)
        for k, v in enumerate(native):
            want = fsum(exp(w)*(a.base*v + dict(a.atoms).get(k,0.))
                        for w, a in zip(t.logs, f))
            self.assertAlmostEqual(actual[k], want, places=14)

    def test_no_labels_in_prior(self):
        f = pages(0)
        t = Trust.start()
        p = t.predict(f)
        other = (f[0], *f[:0:-1])
        self.assertEqual(p, t.predict(other))
        ev = tuple(a.loss(3, 8.) for a in f)
        left, right = t.observe(ev), t.observe((ev[0], *ev[:0:-1]))
        f = pages(1)
        self.assertEqual(left.predict(f), right.predict((f[0], *f[:0:-1])))
        self.assertNotEqual(left.predict(f), right.predict(f))

    def test_nearly_absent_posting(self):
        # A double-precision probability of exp(-1000) would round to zero.
        t = Trust.start(1).observe((0., 1000.))
        p = t.predict(pages(1, 1))
        self.assertTrue(999. < p.loss(1, 2000.) < 1005.)
        self.assertTrue(1999. < p.loss(7, 2000.) < 2005.)

    def test_product(self):
        rng = np.random.Generator(np.random.PCG64(1405))
        f, losses = [], []
        for i, y in enumerate(rng.integers(25, size=256)):
            h = pages(i)
            f.append((h, int(y)))
            losses.append(tuple(v.loss(int(y),log(25.)) for v in h))
        outputs = []
        for mode in ("posterior", "pooled", "fixed"):
            t = Trust.start(mode=mode)
            observed = []
            for (h, y), x in zip(f, losses):
                observed.append(t.predict(h).loss(y,log(25.)))
                t = t.observe(x)
            got = np.array(observed)
            self.assertLess(max(product(np.array(losses), got, mode)), 1e-10)
            outputs.append(got)
            got = got.copy()
            got[10] += 1.e-5
            got[11] -= 1.e-5
            with self.assertRaises(ValueError):
                product(np.array(losses), got, mode)
            with self.assertRaises(ValueError):
                t.predict(h)
        self.assertFalse(np.allclose(outputs[1], outputs[2]))
        self.assertFalse(np.allclose(outputs[0], outputs[1]))

    def test_bad_state(self):
        for call in (lambda: Trust.start(24), lambda: Trust.start(0),
                     lambda: Trust.start(1).observe((float("nan"), 1.)),
                     lambda: Trust.start(1).predict(pages(1, 1)),
                     lambda: Trust.start().observe((1.,)),
                     lambda: Trust("fixed", 2, (log(.6), log(.4))),
                     lambda: Trust.start(1, "invalid"),
                     lambda: Trust.start().predict(pages(0)).loss(-1, 0.)):
            with self.assertRaises(ValueError):
                call()
