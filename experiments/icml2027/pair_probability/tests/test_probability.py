"""Small made-up inputs. No trained asset, neural framework or registered fit."""

import math
from unittest import TestCase
from unittest.mock import patch

from equality_probe.design import Quartet
from pair_probability import Head, SLOTS, Work, distribution, features
from pair_probability.__main__ import Capture, verify_moves
from pair_probability.layout import VARIANTS, variants
from pair_probability.stats import contrast, panel


def fixture(i):
    return bytes((i + j) % 6 for j in range(16)), bytes((3*i - j) % 7 for j in range(16))


def visits(mode, pages):
    a, b = pages
    if mode == "add":
        return list(a+b)
    return [tuple(sorted((x, y))) for i, x in enumerate(a) for j, y in enumerate(b)
            if mode == "cross" or j == (i + int(mode == "shifted")) % 16]


class TestProbability(TestCase):
    def test_two_steps_against_kernel(self):
        rows = [fixture(i) for i in range(5)]
        targets = (6, 17, 25, 3)
        for mode, n in SLOTS.items():
            head, work = Head(mode), Work()
            # With zero initialization, the SGD step at each probe is a sum
            # of residuals multiplied by the feature Gram matrix plus bias.
            terms = [visits(mode, pages) for pages in rows]
            gram = [[1 + sum(a.count(t) for t in b)/n for a in terms[:4]] for b in terms]
            z = [[0.0]*96 for _ in rows]
            for step in range(2):
                p = []
                for scores in z[:4]:
                    num = [math.exp(x-max(scores)) for x in scores]
                    p.append([e/sum(num) for e in num])
                expected = -sum(math.log(p[i][k]) for i, k in enumerate(targets))/4
                self.assertAlmostEqual(head.update(rows[:4], targets, work), expected, places=11)
                for j, pages in enumerate(rows):
                    observed = head(pages)
                    for k in range(96):
                        z[j][k] += sum(g*((targets[i] == k)-p[i][k])
                                       for i, g in enumerate(gram[j]))
                        self.assertAlmostEqual(observed[k], z[j][k], places=11)
            self.assertEqual(work.report(mode)["visits"], 8*n)
            self.assertEqual(work.coordinates, 2*sum(len(set(t)) for t in terms[:4]))
            self.assertEqual(head.steps, 2)
            self.assertEqual(len(head.digest()), 64)

    def test_masks_extremes_and_unseen(self):
        for mode in SLOTS:
            h = Head(mode)
            h.update([fixture(i) for i in range(4)], (1, 2, 3, 4))
            self.assertEqual(h((None, None)), tuple(h.bias))
            w = Work()
            novel = bytes([85]*16)
            self.assertEqual(h((novel, novel), w), tuple(h.bias))
            self.assertEqual(w.coordinates, 1)
            self.assertEqual(w.visits, SLOTS[mode])
            self.assertEqual(sum(features(mode, (None, novel)).values()),
                             16 if mode == "add" else 0)
            for bad in [(bytes(15), None), (None, bytes([96]*16))]:
                with self.assertRaises(ValueError):
                    h(bad)
        p, normalizer = distribution([3000.0] + [-3000.0]*95)
        self.assertEqual((p[0], sum(p), normalizer), (1.0, 1.0, 3000.0))

    def test_layout_transfer(self):
        views = variants(5)
        self.assertEqual(tuple(views), VARIANTS)
        for name, questions in views.items():
            for k, item in enumerate(questions):
                for i in range(4):
                    self.assertEqual(item.q.rows[i ^ k][:-48], questions[0].q.rows[i][:-48])
                    prefix = item.q.rows[i][:-32]
                    self.assertLess(max(prefix), 90)
                    high = sorted(x for x in prefix if x >= 80)
                    expected = [82, 82, 83, 83] if name == "unseen" else [80, 80, 81, 81]
                    if name == "distractors":
                        expected = [80]*6 + [81]*6
                    self.assertEqual(high, expected)
        with self.assertRaises(ValueError):
            Capture().layout(views["fresh"][:3], False)

    def test_lookup_receives_only_shuffled_prefix_and_misses_stay(self):
        prefixes = tuple(bytes([i])*624 + bytes(16) for i in range(4))
        q = Quartet(tuple(p+bytes([91])*32 for p in prefixes), (3, 2, 1, 0), 123)
        def mock(xs, *, audit):
            self.assertTrue(audit)
            self.assertEqual(xs, prefixes[::-1])
            return tuple(((1, 0), (x[16:32], x[:16])) for x in xs)
        capture = Capture()
        with patch("pair_probability.__main__.checked", mock):
            pages = capture.quartet(q, (0, 18), True, fitting=True)
        self.assertEqual(capture.hits, 0)
        self.assertEqual(tuple(x[0][0] for x in pages), (0, 1, 2, 3))
        for n in (82, 91):
            invalid = Quartet((bytes([n])*672,)*4, q.order, 0)
            with self.assertRaises(ValueError):
                capture.quartet(invalid, (0, 1), False, fitting=True)

    def test_permutations_and_guards(self):
        heads = {m: Head(m) for m in SLOTS}
        rows = [fixture(i) for i in range(4)]
        for h in heads.values():
            h.update(rows, (3, 4, 5, 6))
        a, b = zip(*rows)
        common = [(x[::-1], y[::-1]) for x, y in zip(a, b)]
        split = [(x[::-1], y) for x, y in zip(a, b)]
        views = {k: Capture() for k in ("fresh", "common", "split")}
        fingerprints = {k: panel(heads, [(r,)], four=False)[1]
                        for k, r in zip(views, (rows, common, split))}
        verify_moves(views, fingerprints)
        self.assertNotEqual(fingerprints["split"]["aligned"], fingerprints["fresh"]["aligned"])
        views["common"].addresses.append((3, 1))
        with self.assertRaises(ValueError):
            verify_moves(views, fingerprints)
        views["common"].addresses.clear()
        fingerprints["split"]["cross"] = b""
        with self.assertRaises(ValueError):
            verify_moves(views, fingerprints)

    def test_group_scores_all_ids_and_signs(self):
        heads = {m: Head(m) for m in SLOTS}
        heads["add"].bias[90] = heads["add"].bias[91] = 10.
        groups = [[(fixture(0),)*4]*4]*2
        result, _ = panel(heads, groups, four=True)
        s = result["scores"]
        self.assertEqual((s["add"]["near_ties"], s["add"]["correct"], s["add"]["strict"]),
                         (32, 16, 0))
        self.assertEqual(s["aligned"]["correct"], 0)
        self.assertAlmostEqual(s["aligned"]["geometric_probability"], 1/96)
        self.assertEqual(result["contrasts"]["add_minus_aligned"]["negative"], 2)
        contrasts = contrast([2., 1., 1e-12], [1., 2., 0.])
        self.assertEqual([contrasts[x] for x in ("positive", "negative", "tied")], [1, 1, 1])
