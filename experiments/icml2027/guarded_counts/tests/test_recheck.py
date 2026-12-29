"""Generated CPU examples only. Neither the data loader nor the reader is imported."""

import copy
import math
import unittest

import numpy as np

from guarded_counts import recheck as r


class AddressTest(unittest.TestCase):
    def test_external_excludes_raw_pair_and_query(self):
        pages = np.array([[x] * 16 for x in (0, 3, 0, 248069, 0, 3)], dtype=np.uint32)
        counts, n = r._outside(pages.ravel(), [4, 1])
        self.assertEqual(n, 48)
        self.assertEqual(counts[[0, 3, 248069]].tolist(), [32, 0, 16])
        counts, n = r._outside(pages.ravel(), [4, -1])
        self.assertEqual(n, 64)
        self.assertEqual(counts[[0, 3, 248069]].tolist(), [32, 16, 16])
        for bad in ([0, 0], [-1, 1], [5, -1], [0, 6]):
            with self.assertRaises(ValueError):
                r._outside(pages.ravel(), bad)

    def test_fp32_duplicate_pooling_and_abstention(self):
        ids = np.array([7, 3, 7, 8] + [-1] * 28)
        w = np.zeros((4, 32))
        w[:, :4] = [
            [0.2, 0.3, 0.2, 0],
            [0.125, 0.25, 0.125, 0.25],
            [0.125, 0.25, 0.25, 0],
            [0.375 + 1e-12, 0.375, 0, 0],
        ]
        threshold = np.array([0.3, 0.25, 0.375, 0.25], dtype=np.float32)
        np.testing.assert_array_equal(r._proposals(ids, w, threshold), [7, -1, -1, -1])

    def test_revert_both_pages_only_on_changed_slots(self):
        ids = np.arange(32)
        freq = np.zeros(32, dtype=int)
        freq[[1, 16]] = 9
        w = np.zeros((4, 32))
        w[:, :2] = [[0.25, 0.25], [0.5, 0.1], [0.05, 0.55], [0.3, 0.4]]
        w[:, 16:18] = [[0.2, 0.1], [0.07, 0.03], [0, 0], [0.07, 0.03]]
        fallback = np.array([0.2, 0.3, 0.4, 0.2], dtype=np.float32)
        original = np.array([-1, 0, 1, 1])
        arms, counts = r._alternatives(
            ids, w, fallback, original, freq, np.random.default_rng(26001)
        )
        native, raw, restored, shuffled = arms
        np.testing.assert_array_equal(native, w)
        np.testing.assert_array_equal(r._proposals(ids, raw, fallback), [0, 0, -1, 0])
        self.assertEqual(counts[0], 3)
        np.testing.assert_array_equal(restored[[0, 2, 3]], w[[0, 2, 3]])
        np.testing.assert_array_equal(restored[1], raw[1])
        self.assertNotEqual(raw[0, 16], w[0, 16])
        self.assertNotEqual(restored[1, 16], w[1, 16])
        np.testing.assert_array_equal(r._proposals(ids, shuffled, fallback), original)
        with self.assertRaises(ValueError):
            r._alternatives(ids, w, fallback, np.zeros(4), freq, np.random.default_rng(26001))

    def test_shuffle_distinct_ids_in_first_occurrence_order(self):
        ids = np.array([6, 2, 6, 1] + [-1] * 28)
        w = np.zeros((4, 32))
        w[:, :4] = 0.04
        rng = np.random.default_rng(26003)
        arms, changed = r._alternatives(ids, w, np.full(4, 0.84), np.full(4, -1), np.arange(7), rng)
        expected = np.random.default_rng(26003)
        a, b, c = expected.permutation([6, 2, 1])
        factors = 1 / (1 + np.array([a, b, a, c]))
        np.testing.assert_allclose(arms[3, 0, :4], 0.16 * factors / factors.sum())
        self.assertEqual(changed, [0, 0])
        self.assertEqual(rng.random(), expected.random())


class LossTest(unittest.TestCase):
    def test_lexical_fallback_and_roundoff(self):
        ids = np.array([1, 2, 1] + [-1] * 29)
        w = np.zeros((4, 4, 32))
        w[:, :, :3] = [0.25, 0.5 + 1e-7, 0.25]
        prior = (2 + 1 / 248070) / 20
        loss = r._losses(ids, w, np.array([17, 2]), 19, np.ones(32, dtype=int))
        self.assertAlmostEqual(loss[0], -4 * math.log(prior))
        self.assertAlmostEqual(loss[-1], -28 * math.log(prior))
        for x in loss[1:-1]:
            self.assertAlmostEqual(x, -4 * math.log(0.5 * prior + 0.25 / (1 + 1e-7)))

    def test_aligned_bootstrap_and_tamper_detection(self):
        rows = np.random.default_rng(7).uniform(5, 50, (7, 6))
        gaps = (rows[:, 3, None] - rows[:, [1, 4]]) / 256
        rng = np.random.default_rng(25094)
        draws = rng.integers(0, 7, (10000, 7))
        limits = np.quantile(gaps[draws].mean(1), [0.025, 0.975], axis=0).T
        packet = dict(scores={}, paired={}, reverts=dict(guarded=5, shuffle=3))
        for i, key in enumerate(("fallback", "native", "raw", "guarded", "shuffle")):
            packet["scores"][key] = dict(
                active=float(rows[:, i].mean() / 32),
                inactive=float(rows[:, 5].mean() / 224),
                all=float(rows[:, [i, 5]].sum(1).mean() / 256),
            )
        for j, name in enumerate(("native", "shuffle")):
            packet["paired"][name] = dict(
                change=float(gaps[:, j].mean()), interval95=limits[j].tolist()
            )
        r._compare(rows, [5, 3], packet)
        for key in ("reverts", "interval", "inactive", "active"):
            bad = copy.deepcopy(packet)
            if key == "reverts":
                bad[key]["shuffle"] += 1
            elif key == "interval":
                bad["paired"]["native"]["interval95"][0] += 1e-5
            else:
                bad["scores"]["guarded"][key] += 1e-13 if key == "inactive" else 1e-5
            with self.assertRaises(ValueError):
                r._compare(rows, [5, 3], bad)

        # A close numerical match cannot turn an exact tie into a directional pass.
        rows[:, 1] = rows[:, 3]
        packet["scores"]["native"] = packet["scores"]["guarded"]
        packet["paired"]["native"] = dict(change=0.0, interval95=[-1e-14, -1e-14])
        with self.assertRaisesRegex(ValueError, "interval decision"):
            r._compare(rows, [5, 3], packet)

    def test_unknown_role(self):
        with self.assertRaises(ValueError):
            r.verify(None, None, "out", {})
