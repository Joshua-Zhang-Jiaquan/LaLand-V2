"""Generated causal keys and dense probability checks only."""

from math import expm1, log
import unittest

import numpy as np

from interval_reference import reference

C = log(2) / 4
ODDS = expm1(C)


def scan(ids):
    """Build the four most recent successor records by literal prefix comparisons."""
    rows = []
    for t in range(len(ids) - 256, len(ids)):
        row = []
        for pos in range(t - 1, 3, -1):
            if ids[pos - 4 : pos] != ids[t - 4 : t]:
                continue
            n = 4
            while n < min(16, pos) and ids[pos - n - 1] == ids[t - n - 1]:
                n += 1
            row.append((pos, ids[pos], n))
            if len(row) == 4:
                break
        rows.append(tuple(row))
    return rows


def generated(remote, start):
    prefix = remote + list(range(200, 221)) + list(range(1, 9))
    ids = prefix + start + list(range(1000, 1256 - len(start)))
    return reference(scan(ids), len(remote), ids, np.full(256, log(2048)))


def worst(result, name):
    # Exhaustively compare all intervals, including the empty interval.
    totals = np.r_[0, np.cumsum(result[name] - result["buffer"])]
    return max(float((totals[j:] - totals[j]).max()) for j in range(257))


class Reference(unittest.TestCase):
    def test_uncapped_loses_after_a_hit(self):
        # 1..8 -> 9, then 2..9 -> 10. The first copy is right, the next is wrong.
        r = generated(list(range(1, 11)), [9, 0])
        self.assertEqual(np.flatnonzero(r["active"]).tolist(), [0, 1])
        self.assertEqual(np.flatnonzero(r["hit"]).tolist(), [0])
        self.assertGreater(r["uncapped"][1] - r["buffer"][1], C)
        self.assertGreater(worst(r, "uncapped"), C)
        self.assertLessEqual(np.cumsum(r["uncapped"] - r["buffer"]).max(), C + 1e-12)
        self.assertLess(worst(r, "capped"), C)

    def test_fixed_loses_after_three_misses(self):
        # The oldest complete context wins at each of three overlapping keys.
        remote = sum((list(range(j, j + 8)) + [90 + j] for j in (1, 2, 3)), [])
        r = generated(remote, [9, 10, 11])
        self.assertEqual(np.flatnonzero(r["active"]).tolist(), [0, 1, 2])
        self.assertFalse(r["hit"].any())
        self.assertAlmostEqual(worst(r, "fixed"), -3 * log(1 - ODDS / (2 * (1 + ODDS))))
        self.assertGreater(worst(r, "fixed"), C)
        self.assertLess(worst(r, "capped"), C)

    def test_ties_crop_and_abstention(self):
        rows = [()] * 256
        rows[:6] = [
            ((34, 3, 13), (27, 1, 14), (23, 2, 14), (19, 2, 14)),
            ((40, 2, 9), (25, 2, 9)),  # tied recent winner excludes the remote one
            ((30, 1, 13), (22, 2, 12)),  # p == cut disappears but is not remote
            ((23, 2, 7),),
            ((29, 3, 8),),
            ((45, 1, 6), (34, 2, 15)),  # clipping leaves length 4 behind length 6
        ]
        p = np.full(256, log(4))
        r = reference(rows, 30, [2] * 256, p)
        self.assertEqual(np.flatnonzero(r["active"]).tolist(), [0, 4])
        self.assertEqual(np.flatnonzero(r["hit"]).tolist(), [0])
        base = 0.25 * 0.75  # one buffered miss, starting at even odds
        vote = (base + 2 / 3) / 2
        self.assertAlmostEqual(r["buffer"][0], -log(base))
        self.assertAlmostEqual(r["capped"][0], -log((base + ODDS * vote) / (1 + ODDS)))
        self.assertGreater(r["buffer"][5], p[5])
        for key in ("buffer", "capped", "uncapped", "fixed", "odds", "active", "hit"):
            self.assertEqual(r[key].shape, (257 if key == "odds" else 256,))
            self.assertEqual(r[key].dtype, np.bool_ if key in ("active", "hit") else np.float64)
        for name in ("capped", "uncapped", "fixed"):
            np.testing.assert_array_equal(r[name][~r["active"]], r["buffer"][~r["active"]])

    def test_dense_rolling_distribution(self):
        # Literal full-vocabulary probability updates, no log-space identities.
        rng = np.random.default_rng(44)
        ids = rng.integers(0, 4, 256)
        probs = rng.uniform(1, 10, (256, 4))
        probs /= probs.sum(1, keepdims=True)
        rows = []
        expected = {k: [] for k in ("buffer", "capped", "fixed", "uncapped")}
        weights = dict(capped=ODDS, fixed=ODDS, uncapped=ODDS)
        history, beta = [log(ODDS)], 1.0
        for j, (y, neural) in enumerate(zip(ids, probs)):
            a, b, c = rng.integers(0, 4, 3)
            rows.append(((45, a, 5), (38, b, 5), (27, c, 8)))
            local = np.bincount([a, b], minlength=4) / 2
            q = (neural + local) / 2
            buf = (neural + beta * q) / (1 + beta)
            beta *= q[y] / neural[y]
            expected["buffer"].append(-log(buf[y]))
            distant = (buf + np.eye(4)[c]) / 2
            for name, odds in weights.items():
                mix = (buf + odds * distant) / (1 + odds)
                self.assertAlmostEqual(mix.sum(), 1)
                expected[name].append(-log(mix[y]))
            ratio = distant[y] / buf[y]
            weights["uncapped"] *= ratio
            weights["capped"] = min(ODDS, weights["capped"] * ratio)
            history.append(log(weights["capped"]))
        r = reference(rows, 30, ids, -np.log(probs[np.arange(256), ids]))
        for key, values in dict(expected, odds=history).items():
            np.testing.assert_allclose(r[key], values, rtol=0, atol=1e-12)
        self.assertLessEqual(worst(r, "capped"), C + 1e-12)

    def test_causal_and_extreme(self):
        rows = [((12, 0, 8),)] * 256
        ids = np.ones(256, dtype=np.uint32)
        p = np.full(256, 1000.0)
        x = reference(rows, 30, ids, p)
        self.assertAlmostEqual(x["odds"][32], log(ODDS) - 32 * log(2))
        ids[90:] = 0
        p[90] = 1e30
        ids[91] = 1
        y = reference(rows, 30, ids, p)
        for key in x:
            stop = 91 if key == "odds" else 90
            np.testing.assert_array_equal(y[key][:stop], x[key][:stop])
            self.assertTrue(np.isfinite(y[key]).all())
        self.assertAlmostEqual(y["odds"][91], log(ODDS))
        self.assertAlmostEqual(y["odds"][92], log(ODDS) - log(2))
        self.assertLessEqual(worst(x, "capped"), C + 1e-9)

    def test_invalid(self):
        ids = np.ones(256, dtype=int)
        base = np.zeros(256)
        for p in (base[:20], base.astype(np.float32), base - 1, base + np.inf, base + np.nan):
            with self.assertRaises(ValueError):
                reference([()] * 256, 30, ids, p)
        for row in (
            ((9, 0, 10),),
            ((11, 0, 7), (12, 1, 5)),
            ((12, 1, 17),),
            ((19, -1, 8),),
            ((19, 1, 8),) * 5,
        ):
            with self.assertRaises(ValueError):
                reference([row] * 256, 30, ids, base)
        for row in (((60, 1, 9),), ((11, 0, 8),)):
            with self.assertRaises(ValueError):
                reference([row] * 256, 30, np.ones(316, dtype=int), base)
