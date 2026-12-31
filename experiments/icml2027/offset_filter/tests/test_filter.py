"""Full-vocabulary checks on generated histories and algebraic posterior cases."""

import math
import unittest

import numpy as np

from offset_filter import score
from suffix_cache.engine import collect
from suffix_cache.oracle import _scan


N = 256
METHODS = ("offset", "uniform", "newest", "strength")
FLAGS = ("changed_uniform", "changed_newest", "split")


def fixture():
    ids = np.zeros(4096, dtype=np.int64)
    ids[-272:] = np.arange(1, 273)
    for start in (100, 650, 1200):
        ids[start : start + 272] = ids[-272:]
    # A newer occurrence re-enters at the 16-ID cap with a conflicting successor.
    ids[1216 + 4] = 288
    ids[1216 + 21] = 289
    ids[666 + 46] = 290
    rng = np.random.default_rng(42)
    neural = rng.dirichlet(np.ones(300), size=N)
    return ids, neural


def dense(ids, neural):
    # Scan every visible prefix. Keep posterior slots at absolute historical
    # positions, use an independent dense transition and normalize over all IDs.
    state = np.zeros(len(ids))
    expected = {k: [] for k in (*METHODS, "carry", *FLAGS)}
    for t in range(N):
        cut = len(ids) - N + t
        row = _scan(ids[:cut])
        best = max((m for _, _, m in row), default=0)
        slots = np.array([j for j, _, m in row if m == best], dtype=int)
        carry = state[slots - 1] * 0.75
        c = carry.sum()
        pred = {k: neural[t].copy() for k in METHODS}
        if slots.size:
            votes = np.eye(neural.shape[1])[ids[slots]]
            empirical = votes.mean(axis=0)
            q = (neural[t] + empirical) / 2
            pred["offset"] = (1 - c) * q + carry @ votes
            pred["uniform"] = (1 - c) * q + c * empirical
            pred["newest"] = (1 - c) * q + c * votes[slots.argmax()]
            rate = 0.875 if best >= 5 else 0.5
            pred["strength"] = (1 - rate) * neural[t] + rate * empirical
        expected["carry"].append(c)
        expected["split"].append(len(set(ids[slots])) > 1)
        for k in ("uniform", "newest"):
            expected["changed_" + k].append(
                np.max(abs(pred[k] - pred["offset"])) > 1e-14
            )
        # Only here is the accepted ID revealed.
        y = ids[cut]
        for k, v in pred.items():
            np.testing.assert_allclose(v.sum(), 1.0, rtol=1e-14)
            expected[k].append(-np.log(v[y]))
        state.fill(0)
        if slots.size:
            source_mass = (1 - c) / (2 * slots.size) + carry
            state[slots] = source_mass * votes[:, y] / pred["offset"][y]
    return expected


def neural_nll(ids, neural):
    return -np.log(neural[np.arange(N), ids[-N:]])


class Filter(unittest.TestCase):
    def test_full_vocabulary_and_block_boundary(self):
        ids, neural = fixture()
        expected = dense(ids, neural)
        got = score(neural_nll(ids, neural), ids[-N:], collect(ids))
        self.assertEqual(set(got), set(expected))
        for name, arr in got.items():
            self.assertEqual(arr.shape, (N,))
            if name in FLAGS:
                self.assertEqual(arr.dtype, np.bool_)
                np.testing.assert_array_equal(arr, expected[name])
                self.assertTrue(arr.any(), name)
            else:
                self.assertEqual(arr.dtype, np.float64)
                np.testing.assert_allclose(arr, expected[name], rtol=0, atol=1e-13)
        self.assertEqual(got["carry"][0], 0.0)
        self.assertGreater(got["carry"][32], 0.7)
        self.assertGreater(got["carry"][224], 0.7)

    def test_denominator_and_matched_carry(self):
        # P(3)=1/4 and two matching votes yield posterior (4/11,4/11,0).
        rows = [()] * N
        rows[0] = ((90, 3, 6), (60, 3, 6), (10, 8, 6))
        rows[1] = ((151, 8, 4), (120, 7, 7), (91, 3, 7), (61, 4, 7))
        rows[2] = ((121, 6, 8), (92, 6, 8), (62, 6, 8))
        y = [3, 7, 6] + [1] * (N - 3)
        got = score(np.full(N, math.log(4)), y, rows)
        c = 6 / 11
        self.assertAlmostEqual(got["carry"][1], c)
        q = (1 / 4 + 1 / 3) / 2
        for key, extra in (("offset", 0), ("uniform", c / 3), ("newest", c)):
            self.assertAlmostEqual(math.exp(-got[key][1]), (1 - c) * q + extra)
        # The newest control's successful proposal cannot update the main state.
        self.assertAlmostEqual(got["carry"][2], 3 / 7)
        self.assertTrue(got["changed_uniform"][1])
        self.assertTrue(got["changed_newest"][1])

    def test_duplicates_pooling_and_discontinuities(self):
        rows = [()] * N
        rows[0] = ((80, 2, 4), (40, 2, 4))
        rows[1] = ((81, 4, 5), (41, 7, 5))
        rows[2] = ((82, 4, 6), (22, 8, 6))
        rows[3] = ((83, 8, 7), (61, 8, 7))
        rows[4] = ()
        rows[5] = ((85, 4, 9),)
        rows[6] = ((96, 4, 4),)
        got = score(np.zeros(N), [2, 4, 4, 8] + [4] * (N - 4), rows)
        np.testing.assert_array_equal(got["changed_uniform"][:4], [0, 0, 1, 0])
        np.testing.assert_array_equal(got["changed_newest"][:4], [0, 1, 0, 0])
        np.testing.assert_array_equal(got["split"][:4], [0, 1, 1, 0])
        np.testing.assert_array_equal(got["carry"][4:7], 0)
        self.assertEqual(got["strength"][0], 0)

    def test_prefix_mutation(self):
        ids, neural = fixture()
        ref = score(neural_nll(ids, neural), ids[-N:], collect(ids))
        for t in (0, 21, 32, 107, 255):
            changed = ids.copy()
            changed[-N + t :] = 299
            got = score(neural_nll(changed, neural), changed[-N:], collect(changed))
            for name in METHODS:
                np.testing.assert_array_equal(got[name][:t], ref[name][:t])
            for name in ("carry", *FLAGS):
                np.testing.assert_array_equal(got[name][: t + 1], ref[name][: t + 1])

    def test_one_row_then_one_observation(self):
        class Guard:
            def __init__(self, tag, values):
                self.tag, self.values = tag, values

            def __len__(self):
                return N

            def __getitem__(self, t):
                events.append((self.tag, t))
                return self.values[t]

        events = []
        ids, neural = fixture()
        score(
            neural_nll(ids, neural),
            Guard("accept", ids[-N:]),
            Guard("row", collect(ids)),
        )
        self.assertEqual(
            events, [(name, i) for i in range(N) for name in ("row", "accept")]
        )

    def test_extreme_and_empty(self):
        rows = [()] * N
        rows[:3] = [((80, 2, 4),), ((81, 3, 5),), ((82, 6, 6),)]
        base = np.full(N, 1e4)
        base[2] = 1e-25
        got = score(base, [2, 4, 6] + [1] * (N - 3), rows)
        self.assertAlmostEqual(got["offset"][0], math.log(2))
        self.assertEqual(got["carry"][1], 0.75)
        self.assertAlmostEqual(got["offset"][1], 1e4 + math.log(8))
        self.assertEqual(got["offset"][2], 5e-26)
        for name in FLAGS:
            self.assertFalse(got[name].any(), name)
        for name in METHODS:
            np.testing.assert_array_equal(got[name][3:], base[3:])
            self.assertTrue(np.isfinite(got[name]).all())

    def test_invalid_inputs(self):
        y = [2] * N
        rows = [()] * N
        for base in (
            np.zeros(N - 1),
            np.zeros(N, dtype=np.float32),
            np.full(N, np.nan),
            np.full(N, -1.0),
        ):
            with self.assertRaises(ValueError):
                score(base, y, rows)
        for row in (((50, 2, 7), (50, 3, 6)), ((80, 2, 17),), ((50, -1, 4),)):
            with self.assertRaises(ValueError):
                score(np.zeros(N), y, [row] + rows[1:])
