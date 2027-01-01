"""Small complete histories, no model, device or training data."""

from itertools import product
import math
import unittest

import numpy as np

from interval_copy import proposals, State, Reader, UPPER, CAP
from interval_copy.scoring import episode
from interval_copy.stats import worst, _risk, compare


class ProbabilityChecks(unittest.TestCase):
    def test_proposals(self):
        local, remote = proposals(((100, 3, 4), (27, 7, 8), (11, 7, 8), (9, 5, 8)), 40)
        self.assertEqual(local, ((3, 1.0),))
        self.assertEqual(dict(remote), {7: 2 / 3, 5: 1 / 3})
        self.assertFalse(proposals(((100, 3, 8), (28, 4, 8)), 40)[1])
        self.assertFalse(proposals(((100, 3, 4), (32, 4, 7)), 40)[1])
        self.assertFalse(proposals(((44, 3, 8), (32, 4, 8)), 40)[1])
        self.assertFalse(proposals((), 40)[0])

    def test_dense(self):
        row = ((81, 1, 5), (49, 4, 5), (19, 2, 10), (11, 1, 10))
        p = np.array([0.01, 0.2, 0.14, 0.25, 0.40])
        b = np.array([0, 0.5, 0, 0, 0.5])
        d = np.array([0, 0.5, 0.5, 0, 0])
        for a, z in product((-70, -2, 0, 3, 71), (UPPER, -3, -64)):
            s = State(a, z)
            f = s.predict(row, 44)
            w = 0.5 / (1 + math.exp(-a))
            q = 0.5 / (1 + math.exp(-z))
            ref = ((1 - w) * p + w * b) * (1 - q) + q * d
            got = np.exp([-f.observe(i, -math.log(v))[1] for i, v in enumerate(p)])
            np.testing.assert_allclose(got, ref, rtol=1e-13, atol=0)
            self.assertEqual(len(f.extra), 3)

    def test_rare_hit(self):
        s = State()
        row = ((8, 1, 8),)
        for _ in range(200):
            s, *_ = s.predict(row, 12).observe(0, 1.0)
        self.assertLess(s.odds, -130)
        s, loss, _ = s.predict(row, 12).observe(1, 1e6)
        self.assertLess(loss, 150.0)
        self.assertEqual(s.odds, UPPER)

    def test_order(self):
        r = Reader([1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8], 9, 1)
        with self.assertRaises(ValueError):
            r.observe(0, 2.1)
        f = r.predict()
        self.assertTrue(f.admitted)
        self.assertIs(f, r.predict())
        for token, loss in ((-1, 0.0), (True, 1.0), (1, float("inf")), (1, -2)):
            with self.assertRaises(ValueError):
                r.observe(token, loss)
            self.assertIs(f, r.predict())
        self.assertEqual(r.observe(0, 2.1), f.observe(0, 2.1)[1])
        with self.assertRaises(ValueError):
            r.predict()

    def test_every_contiguous_interval(self):
        x = np.empty((2**9, 256))
        for i, answers in enumerate(product((1, 0), repeat=9)):
            s = State()
            x[i].fill(0.0)
            for j, y in enumerate(answers):
                s, q, b = s.predict(((16, 1, 10),), 20).observe(y, 2.3 if y else 0.7)
                x[i, j] = q - b
            self.assertAlmostEqual(
                max(0.0, max(x[i, a:b].sum() for a in range(9) for b in range(a + 1, 10))),
                worst(x[i]),
                places=12,
            )
        self.assertLessEqual(worst(x).max(), CAP + 1e-12)

    def test_online_against_independent_reference(self):
        rng = np.random.default_rng(42)
        seq = rng.integers(0, 17, size=1280)
        seq[1016:1120] = seq[64:168]
        seq[1136:1238] = seq[125:227]
        seq[1262:] = seq[1052:1070]
        prefix = seq[:-256].tolist()
        base = rng.exponential(2.5, size=256)
        for cut in (0, 256, 512):
            r = Reader(prefix, cut, 256)
            rows = []
            losses = []
            for t, v in zip(seq[-256:], base, strict=True):
                rows.append(r.index.lookup())
                r.predict()
                losses.append(r.observe(int(t), float(v)))
            out, errors = episode(seq, base, rows, cut)
            np.testing.assert_array_equal(out["capped"], losses)
            self.assertEqual(bool(out["active"].any()), cut > 0)
            self.assertLess(max(errors.values()), 1e-10)
            self.assertLessEqual(worst(out["capped"] - out["buffer"]), CAP + 1e-12)

    def test_no_lookahead(self):
        from interval_copy.greedy import Session
        from guard_greedy.tests.test_projection import Toy

        prefix = list(range(8)) + [9, 10, 11] + list(range(8))
        a, b = Session(Toy(), prefix, start=11), Session(Toy(), prefix, start=11)
        self.assertEqual(a.guard.predict(), b.guard.predict())
        self.assertTrue(a.guard.predict().admitted)
        a1 = next(a.teacher_forced([9]))
        b1 = next(b.teacher_forced([10]))
        self.assertEqual(a1.greedy, b1.greedy)
        self.assertNotEqual(a.guard.state.odds, b.guard.state.odds)
        self.assertEqual(len(list(a.generate(20))), 20)
        self.assertEqual(a.reader.calls, 21)


class Statistics(unittest.TestCase):
    def test_contrasts_and_risk(self):
        shape = (36, 2, 2, 256)
        mask = np.ones(shape, dtype=bool)
        empty = ~mask
        records = {
            k: np.ones(shape)
            for k in (
                "buffer",
                "capped",
                "uncapped",
                "fixed",
                "guarded",
                "full_budget",
                "strict_budget",
            )
        }
        records["capped"][:, :, 0, 0] = 0.6
        records["full_budget"][:, :, 0, 2] = 1.4
        g = _risk(dict(active=mask, hit=empty), records)
        d = {k: g for k in ("neural65", "neural131")}
        out = compare(d, d)
        self.assertTrue(out["decision"]["clipping_advantage"])
        self.assertAlmostEqual(out["neural65"]["primary"]["capped.gain"]["mean"], 0.4 / 256)
        self.assertEqual(out["neural65"]["change"]["capped.exchange"]["ties"], 36)
        self.assertEqual(g[1]["full_budget"]["intervals_above_cap"], 72)
        records["capped"][:, :, 0, 3] = 1.19
        with self.assertRaisesRegex(ValueError, "excess"):
            _risk(dict(active=mask, hit=empty), records)
