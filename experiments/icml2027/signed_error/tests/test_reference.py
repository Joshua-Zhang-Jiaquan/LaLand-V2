"""Scalar vector sums and generated exposure histories with no fitted parameters."""

from copy import deepcopy
import json
from math import fsum, log1p, sqrt
import unittest

import numpy as np
from numpy.testing import assert_array_equal

from signed_error.reference import verify


def explicit(q, v, y, ptr, words, probs):
    """Construct each B explicitly from a word's past offers, one coordinate at a time."""
    out = {k: np.zeros((len(words), 3)) for k in "LWYPM"}
    history = {}
    count, rows = 0, set()
    for t in range(len(y)):
        for i in range(ptr[t], ptr[t+1]):
            past = history.get(words[i], ())
            if not past:
                continue
            if len(past) >= 2:
                count += 1
                rows.add(t)
            variance = fsum(p * (1. - p) for p, _, _ in past)
            denom = sqrt(1. + variance)
            for k in out:
                coeff = [hit if k == "Y" else -p if k == "W" else hit-p for p, hit, _ in past]
                b = []
                for col in range(q.shape[1]):
                    b.append(fsum(a * past[j - int(k == "P")][2][col]
                                  for j, a in enumerate(coeff)))
                third = coeff[-1] if k == "L" else float(v[t] @ b) / denom
                out[k][i] = fsum(coeff)/denom, log1p(variance), third
        # No history changes while scoring this row.
        for i in range(ptr[t], ptr[t+1]):
            history.setdefault(words[i], []).append((probs[i], int(y[t] == words[i]), q[t]))
    return out, dict(active=len(history), eligible_entries=count, eligible_rows=len(rows))


def fixture():
    rng = np.random.default_rng(7361)
    n = 38
    keys = rng.normal(size=(n, 7))
    keys /= np.linalg.norm(keys, axis=1)[:, None]
    keys[::8] = 0.
    directions = rng.uniform(-1., 1., size=keys.shape)
    labels = rng.integers(0, 20, n, dtype=np.int32)
    ptr, words, probs = [0], [], []
    for t in range(n):
        if t % 7 != 1:
            row = rng.permutation(np.r_[5, rng.choice(np.arange(6, 17), t%9, replace=False)])
            p = rng.dirichlet(np.ones(len(row)+1))[:-1]
            words.extend(row)
            probs.extend(p)
            if t % 3 == 0:
                labels[t] = 5
        ptr.append(len(words))
    return (keys, directions, labels, np.array(ptr, np.int32),
            np.array(words, np.int32), np.array(probs))


def small():
    keys = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    directions = np.tile([2., 1.], (4, 1))
    return (keys, directions, np.array([7, 4, 7, 0], np.int32), np.arange(5, dtype=np.int32),
            np.full(4, 7, np.int32), np.array([.2, .2, .8, .5]))


class Reference(unittest.TestCase):
    def test_ragged_scalar_vectors_and_aggregate_schema(self):
        args = fixture()
        observed, support = explicit(*args)
        for x in (*args, *observed.values()):
            x.setflags(write=False)
        result = verify(*args, observed)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        maximum = result.pop("maximum")
        self.assertIs(type(maximum), float)
        self.assertLess(maximum, 1.e-13)
        self.assertEqual(result, support)
        self.assertTrue(all(type(v) is int for v in result.values()))

    def test_cyclic_direction_and_latest_unscaled(self):
        args = small()
        obs, _ = explicit(*args)
        self.assertAlmostEqual(obs["L"][3, 2], .2)
        self.assertAlmostEqual(obs["M"][3, 2], 1./sqrt(1.48))
        self.assertAlmostEqual(obs["P"][3, 2], -1.8/sqrt(1.48))
        self.assertEqual(verify(*args, obs)["eligible_entries"], 2)
        # Cycling the errors in the opposite direction is wrong once m is three.
        obs["P"][3, 2] = (.8*1. + (-.2)*(-2.) + .2*2.) / sqrt(1.48)
        self.assertRaises(ValueError, verify, *args, obs)

    def test_current_and_future_changes_leave_prefix_intact(self):
        before = fixture()
        after = deepcopy(before)
        keys, directions, labels, ptr, words, probs = after
        t = 12
        end = ptr[t+1]
        keys[t:] *= -1.
        labels[t:] += 3000
        probs[ptr[t]:] *= .1
        words[end:] += 3000
        directions[t+1:] *= -.5
        a, _ = explicit(*before)
        b, _ = explicit(*after)
        for k in a:
            assert_array_equal(a[k][:end], b[k][:end])
        self.assertFalse(np.array_equal(a["M"][end:], b["M"][end:]))
        verify(*before, a)
        verify(*after, b)
        self.assertRaises(ValueError, verify, *after, a)

    def test_unoffered_acceptance_and_exact_probability_endpoints(self):
        # The first label is 7 but word 7 is only offered later. At the
        # second offer its previous label disagreed with a certain forecast.
        args = (np.array([[1.], [1.], [-1.], [1.]]), np.full((4, 1), 2.),
                np.array([7, 2, 7, 7], np.int32), np.arange(5, dtype=np.int32),
                np.array([2, 7, 7, 7], np.int32), np.array([0., 1., 0., 1.]))
        out, _ = explicit(*args)
        assert_array_equal(out["M"][1], [0., 0., 0.])
        assert_array_equal(out["M"][2], [-1., 0., -2.])
        assert_array_equal(out["M"][3], [0., 0., -4.])
        assert_array_equal(out["P"][3], [0., 0., 4.])
        self.assertEqual(verify(*args, out)["eligible_entries"], 1)
        # Substituting the current error for the most recent one leaks the label.
        out["L"][2, 2] = 1.
        self.assertRaises(ValueError, verify, *args, out)

    def test_empty_and_maximal_histories(self):
        empty = (np.zeros((1, 1)), np.array([[4.]]), np.array([248069], np.int32),
                 np.array([0, 0], np.int32), np.empty(0, np.int32), np.empty(0))
        out, _ = explicit(*empty)
        self.assertEqual(verify(*empty, out),
                         dict(maximum=0., active=0, eligible_entries=0, eligible_rows=0))
        n, d, width = 256, 64, 79
        keys = np.zeros((n, d))
        keys[:, 0] = 1.
        labels = np.full(n, 42, np.int32)
        ptr = np.arange(n+1, dtype=np.int32)*width
        words = np.tile(np.arange(width, dtype=np.int32), n)
        args = keys, 4.*keys, labels, ptr, words, np.zeros(n*width)
        # Every offer counts, including zero probability and never accepted IDs.
        out = {k: np.zeros((len(words), 3)) for k in "LWYPM"}
        for k in "LYPM":
            out[k][42::width, 0] = np.arange(n)
            out[k][42::width, 2] = (np.arange(n) > 0) if k == "L" else 4.*np.arange(n)
        self.assertEqual(verify(*args, out),
                         dict(maximum=0., active=width, eligible_entries=width*(n-2),
                              eligible_rows=n-2))

    def test_cross_checks_and_per_arm_corruption(self):
        args = small()
        original, _ = explicit(*args)
        for k in original:
            for col in range(3):
                bad = deepcopy(original)
                bad[k][-1, col] += .001
                self.assertRaises(ValueError, verify, *args, bad)
        bad = deepcopy(original)
        bad["L"][0, 0] = 1.e-15
        self.assertRaisesRegex(ValueError, "initial", verify, *args, bad)
        bad = deepcopy(original)
        bad["W"][2, 2] += 7.e-11
        self.assertLess(verify(*args, bad)["maximum"], 1.e-10)
        bad["Y"][2, 2] += 7.e-11
        self.assertRaisesRegex(ValueError, "decomposition", verify, *args, bad)
        bad = deepcopy(original)
        bad["M"][1, 0] -= 7.e-11
        bad["P"][1, 0] += 7.e-11
        self.assertRaisesRegex(ValueError, "early cycle", verify, *args, bad)

    def test_invalid_arrays_and_rows(self):
        args = small()
        q, v, y, ptr, w, p = args
        obs, _ = explicit(*args)
        for index, invalid in (
            (0, (q.tolist(), q.astype(np.float32), np.ma.array(q), q[:, :0], q[:0],
                 np.zeros((257, 2)), np.zeros((4, 65)))),
            (1, (v[:-1], v.astype(np.float32), np.full_like(v, np.inf), v*2.)),
            (2, (y[:-1], y.astype(np.uint32), y-5, y+248070)),
            (3, (ptr[1:], ptr.astype(np.int64), ptr+1, np.array([0, 2, 1, 3, 4], np.int32),
                 np.array([0, 0, 2, 3, 4], np.int32))),
            (4, (w[:-1], w.astype(np.int64), w-20, w+248070)),
            (5, (p[:-1], p.astype(np.float32), p-1., p+1., np.full_like(p, np.nan))),
        ):
            for value in invalid:
                changed = list(args)
                changed[index] = value
                self.assertRaises(ValueError, verify, *changed, obs)
        for value in (np.inf, np.nan, 1.1, 1.e-300):
            changed = q.copy()
            changed[0, 0] = value
            self.assertRaises(ValueError, verify, changed, *args[1:], obs)
        for width, prob in ((80, .01), (2, .51)):
            case = (q[:1], v[:1], y[:1], np.array([0, width], np.int32),
                    np.arange(width, dtype=np.int32), np.full(width, prob))
            self.assertRaises(ValueError, verify, *case, explicit(*case)[0])
        bad = dict(obs)
        del bad["M"]
        for item in (bad, dict(obs, extra=obs["W"]), dict(obs, W=obs["W"].astype(np.float32)),
                     dict(obs, M=obs["M"][:-1]), dict(obs, P=np.full((4, 3), np.nan))):
            self.assertRaises(ValueError, verify, *args, item)
