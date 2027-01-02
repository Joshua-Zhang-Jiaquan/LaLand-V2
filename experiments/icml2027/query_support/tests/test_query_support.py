"""Generated histories only."""

from copy import deepcopy
import json
import unittest

import numpy as np

from query_support import document, render, summarize


def fixture(dtype=np.int32):
    x = np.full(16384, 75, dtype)
    x[:4] = [7, 7, 7, 9]
    x[-256:] = np.tile([9, 9, 8, 8, 9, 9, 7, 10], 32)
    x[12032:12288] = np.tile([8, 8, 8, 8, 9, 9, 8, 8], 32)
    single = np.full((256, 4), -99, np.int64)
    intact = single.copy()
    for j in range(256):
        near = 16128 + j - 4096
        a, b = (([0], [0, 3, 1]), ([0, 3], [0, 1]), ([0, 1], [0, near]),
                ([0, near], [0]), ([0, near], [0, 3]), ([0, 1], [0, 3, near]),
                ([0, 1], [1, 0]), ([0], [1]))[j % 8]
        single[j, :len(a)] = a
        intact[j, :len(b)] = b

    def view(p):
        valid = p >= 0
        w = np.full_like(p, -7)
        w[valid] = x[p[valid]]
        p[~valid] = 9999999
        return p, w, valid

    return x, view(single), view(intact)


class Support(unittest.TestCase):
    def test_order_duplicates_and_counts(self):
        x, a, b = fixture()
        r = document(x, a, b)
        self.assertEqual(r["positions"], dict(single=14*32, intact=16*32,
                                               intersection=8*32, union=22*32, changed=7*32))
        self.assertEqual(r["words"], dict(single=11*32, intact=12*32,
                                           intersection=9*32, union=14*32, changed=5*32))
        self.assertEqual(r["gold"], dict(single=128, intact=160, gained=96, lost=64,
                                         both=64, neither=32, single_far=64, intact_far=128,
                                         single_far_only=64, intact_far_only=96,
                                         gained_far_only=32, lost_far_only=32))
        self.assertEqual(document(x.astype(np.int64), a, tuple(v[:, ::-1] for v in b)), r)
        self.assertEqual(json.loads(json.dumps(r)), r)

    def test_pooled_fractions_and_switch_contributions(self):
        row = document(*fixture())
        s = summarize([row] * 64)
        self.assertEqual(s["positions"]["retained"], 8 / 14)
        self.assertEqual(s["positions"]["of_intact"], .5)
        self.assertEqual(s["positions"]["iou"], 8 / 22)
        self.assertEqual(s["words"]["retained"], 9 / 11)
        self.assertEqual(s["words"]["mean"]["union"], 14 / 8)
        g = s["gold"]
        self.assertEqual(g["net"], 2048)
        self.assertEqual(g["change_pp"], dict(net=12.5, near_net=12.5, far_only_net=0.))
        text = render(s)
        self.assertEqual(text, render(json.loads(json.dumps(s, sort_keys=True, allow_nan=False))))
        self.assertIn("+12.5000", text)
        self.assertNotIn("9999999", text)

    def test_opposite_directions_and_different_set_sizes(self):
        x, a, b = fixture()
        forward, reverse, same = document(x, a, b), document(x, b, a), document(x, b, b)
        r = summarize([forward, same] * 32)
        self.assertEqual(r["positions"]["retained"], (8 + 16) / (14 + 16))
        self.assertEqual(r["positions"]["iou"], (8 + 16) / (22 + 16))
        self.assertEqual(r["positions"]["changed"], 7 * 32 * 32)
        self.assertEqual(reverse["gold"]["gained"], forward["gold"]["lost"])
        self.assertEqual(reverse["gold"]["lost"], forward["gold"]["gained"])
        self.assertEqual(summarize([forward, reverse] * 32)["gold"]["net"], 0)

    def test_strict_distance_and_empty_far_sets(self):
        x = np.full(16384, 42, np.int64)
        stop = np.arange(16128, 16384, dtype=np.int64)[:, None]
        x[12031:12288] = np.arange(257) % 2
        x[-256:] = np.arange(256) % 2
        # The target matches exactly 4097 positions back but not 4096.
        near = (stop - 4096, x[stop - 4096], np.ones((256, 1), bool))
        far = (stop - 4097, x[stop - 4097], near[2])
        equal = summarize([document(x, near, near)] * 64)
        self.assertIsNone(equal["far_words"]["iou"])
        self.assertIn("—", render(equal))
        for a, b, net in ((near, far, 100.), (far, near, -100.)):
            r = summarize([document(x, a, b)] * 64)
            self.assertEqual(r["gold"]["change_pp"]["far_only_net"], net)
            self.assertEqual(r["gold"]["change_pp"]["near_net"], 0.)
            self.assertEqual(r["gold"]["change_pp"]["net"], net)

    def test_bad_input_and_padding(self):
        x, a, b = fixture()
        p, w, v = a
        for bad in (x[:-1], x.astype(np.uint32), np.ma.array(x), -x):
            with self.assertRaises(ValueError):
                document(bad, a, b)
        for bad in ((p.astype(np.int32), w, v), (p, w.astype(np.int32), v),
                    (p, w, v.astype(np.uint8)), (p[:, :-1], w, v), (p, w),
                    (p, np.ma.array(w), v), (p, w, ~np.ones_like(v))):
            with self.assertRaises(ValueError):
                document(x, bad, b)
        for pos in (-1, 16128, 16129, 16384):
            bad = p.copy()
            bad[0, 0] = pos
            with self.assertRaises(ValueError):
                document(x, a, (bad, w, v))
        future, labels = p.copy(), w.copy()
        future[-1, 0], labels[-1, 0] = 16383, x[-1]
        with self.assertRaises(ValueError):
            document(x, (future, labels, v), b)
        dup = p.copy()
        dup[2, 1] = dup[2, 0]
        with self.assertRaises(ValueError):
            document(x, (dup, w, v), b)
        with self.assertRaises(ValueError):
            document(x, (p, w + 1, v), b)
        inactive = v.copy()
        inactive[-1].fill(False)
        with self.assertRaises(ValueError):
            document(x, (p, w, inactive), b)

    def test_reject_invalid_counts(self):
        row = document(*fixture())
        for size in (63, 65):
            with self.assertRaises(ValueError):
                summarize([row] * size)
        for key, field in (("gold", "gained"), ("positions", "union"),
                           ("far_words", "single"), ("gold", "single_far_only")):
            bad = deepcopy(row)
            bad[key][field] += 1
            with self.assertRaises(ValueError):
                summarize([bad] + [row] * 63)
        with self.assertRaises(ValueError):
            summarize([dict(row, extra=1)] * 64)


if __name__ == "__main__":
    unittest.main()
