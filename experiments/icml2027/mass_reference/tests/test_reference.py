"""Independent dense mixtures on generated histories and extreme odds."""

from math import exp, expm1, log
from unittest import TestCase

import numpy as np

from mass_reference import reference

C = log(2) / 4
H = -expm1(-C)


def scan(ids, start=0):
    """Literal scan of only the visible history, optionally physically cropped."""
    seq = ids.tolist()
    rows = []
    for t in range(len(seq) - 256, len(seq)):
        row = []
        for p in range(t - 1, start + 3, -1):
            if seq[t - 4:t] != seq[p - 4:p]:
                continue
            n = 4
            while n < min(16, p - start) and seq[p - n - 1] == seq[t - n - 1]:
                n += 1
            row.append((p, seq[p], n))
            if len(row) == 4:
                break
        rows.append(tuple(row))
    return rows


class TestMass(TestCase):
    def test_dense_probabilities(self):
        rng = np.random.default_rng(54)
        ids = rng.integers(3, size=512, dtype=np.uint32)
        probs = rng.uniform(0.1, 1, (256, 3))
        probs /= probs.sum(1, keepdims=True)
        local, full = scan(ids, 192), scan(ids)
        r = reference(full, 192, ids, -np.log(probs[np.arange(256), ids[-256:]]))
        expected = {k: [] for k in r}
        odds = np.ones(2)
        free = expm1(C)
        funds = dict(cap=C, half=C, proposal=C)
        for y, p, near, far in zip(ids[-256:], probs, local, full, strict=True):
            vectors, weights = [], []
            for j, row in enumerate((near, far)):
                if row:
                    longest = max(a[2] for a in row)
                    votes = np.bincount([a[1] for a in row if a[2] == longest], minlength=3)
                    v = votes / votes.sum()
                    w = odds[j] / (2 + 2 * odds[j])
                    weights.append(np.r_[1 - w, w * v])
                    q = (p + v) / 2
                    vectors.append((p + odds[j] * q) / (1 + odds[j]))
                    odds[j] *= q[y] / p[y]
                else:
                    weights.append(np.array([1, 0, 0, 0]))
                    vectors.append(p)
            b, f = vectors
            mask = weights[0] > 0
            d = max(0., 1 - np.min(weights[1][mask] / weights[0][mask]))
            expected["gap"].append(d)
            expected["allowance"].append(funds["proposal"])
            mixtures = dict(buffer=b, full=f, uncapped=(b + free * f) / (1 + free))
            free *= f[y] / b[y]
            for name, s in funds.items():
                h = -expm1(-s)
                a = {"cap": h, "half": h / 2,
                     "proposal": min(1, h / (2 * d)) if d else 1}[name]
                mixtures[name] = (1 - a) * b + a * f
                funds[name] = min(C, s + log(mixtures[name][y] / b[y]))
            expected["alpha"].append(a)
            for k, v in mixtures.items():
                self.assertAlmostEqual(v.sum(), 1)
                expected[k].append(-log(v[y]))
        self.assertEqual(set(r), {"buffer", "full", "uncapped", "cap", "half", "proposal",
                                  "gap", "alpha", "allowance"})
        for k, values in expected.items():
            self.assertEqual(r[k].dtype, np.float64)
            np.testing.assert_allclose(r[k], values, atol=2e-12, rtol=0)
        for key in funds:
            s = np.r_[0, (r[key] - r["buffer"]).cumsum()]
            self.assertLessEqual(max(max(s[i:]) - s[i] for i in range(257)), C + 1e-12)

    def test_duplicate_votes_and_crop(self):
        key = [1, 2, 3, 4, 5]
        seq = sum((key + [y, j] for j, y in enumerate((11, 9, 9, 9), 30)), []) + key + [11]
        ids = np.array(seq + list(range(100, 355)), np.int64)
        rows = scan(ids)
        r = reference(rows, 14, ids, np.full(256, log(10)))
        self.assertAlmostEqual(r["gap"][0], 1 / 4)
        self.assertAlmostEqual(r["alpha"][0], 2 * H)
        self.assertAlmostEqual(r["proposal"][0], -log(0.075 + 2 * H / 16))
        # Keep just three tokens left of the final successor. No local key survives.
        s = reference(rows, 23, ids, np.full(256, log(10)))
        self.assertAlmostEqual(s["buffer"][0], log(10))
        self.assertAlmostEqual(s["full"][0], -log(0.075 + 1 / 16))

    def test_zero_cut_and_large_child_odds(self):
        ids = np.arange(512, dtype=np.int64) % 5
        r = reference(scan(ids), 0, ids, np.full(256, 500.))
        self.assertAlmostEqual(r["buffer"][0], log(4))
        self.assertAlmostEqual(r["buffer"][-1], log(2))
        for k in ("full", "uncapped", "cap", "half", "proposal"):
            np.testing.assert_array_equal(r[k], r["buffer"])
        for k, v in dict(gap=0., alpha=1., allowance=C).items():
            np.testing.assert_allclose(r[k], v, rtol=0, atol=1e-15)

    def test_extreme_miss_then_hit(self):
        # The near expert is right then wrong, the full expert wrong then right.
        far = [0, 1, 2, 3, 4, 5, 99, 1, 2, 3, 4, 5, 6, 7]
        ids = np.array(far + [2, 3, 4, 5, 6, 99] + list(range(262)), np.int64)
        r = reference(scan(ids), len(far), ids, np.full(256, 500.))
        self.assertAlmostEqual(r["buffer"][0], log(4))
        self.assertAlmostEqual(r["full"][1], log(6))
        self.assertAlmostEqual(r["allowance"][1], C + log(1 - H / 2))
        # Retain cap odds ~3*expm1(C)*exp(-500) across the first observation.
        self.assertAlmostEqual(r["cap"][1], 500 + log(2) - C, places=12)
        self.assertAlmostEqual(r["allowance"][2], C)

    def test_causal_predecision(self):
        ids = np.arange(512, dtype=np.uint32) % 7
        loss = np.full(256, 3.)
        r = reference(scan(ids), 200, ids, loss)
        ids[-256 + 33:] = 100
        loss[33:] = 500
        other = reference(scan(ids), 200, ids, loss)
        for key in r:
            stop = 34 if key in {"alpha", "gap", "allowance"} else 33
            np.testing.assert_array_equal(r[key][:stop], other[key][:stop])
        self.assertNotEqual(r["full"][33], other["full"][33])

    def test_invalid_history_or_loss(self):
        ids = np.ones(320, dtype=np.int64)
        good = ((63, 1, 16),)
        base = np.zeros(256)
        for row in (((64, 1, 16),), ((63, 2, 16),), ((63, 1, 15),),
                    ((63, 1, 17),), good * 2, ((62, 1, 16),) + good, good * 5):
            with self.assertRaises(ValueError):
                reference([row] * 256, 32, ids, base)
        for bad in (base[:-1], base - 1, base + np.nan, base + 501, base.astype(np.float32)):
            with self.assertRaises(ValueError):
                reference([good] * 256, 32, ids, bad)
        for cut in (-1, 61):
            with self.assertRaises(ValueError):
                reference([good] * 256, cut, ids, base)
