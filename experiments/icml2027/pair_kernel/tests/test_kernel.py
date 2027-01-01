"""Tiny artificial cases. Do not fit on any registered training or development inputs."""

from collections import Counter
from itertools import combinations, product
from math import exp, fsum
from unittest import TestCase
from unittest.mock import patch

from equality_probe.design import Quartet
from pair_kernel import MODES, Scalar, Work, audit, counts, displacement
from pair_kernel.capture import Panel, capture, compare_views, lookup
from pair_kernel.layout import generate
from pair_kernel.stats import score, screen


def pages(i):
    return bytes((j*j + i) % 11 for j in range(16)), bytes((3*j + i*i) % 13 for j in range(16))


def direct(a, b):
    c = sum(x == y for x, y in product(a, b))
    w = sum(x == y for p in (a, b) for x, y in combinations(p, 2))
    return dict(centered=(c-w)/4., within=-w/4., raw=c/4., pooled=(c+w)/124., null=0.)


class TestCounts(TestCase):
    def test_exhaustive_pairs_masks_and_repetition(self):
        examples = [pages(i) for i in range(7)]
        examples.extend([(bytes(16), bytes(16)), (bytes(16), bytes([95])*16)])
        for a, b in examples:
            self.assertEqual(audit((a, b)), counts((a, b)))
            for m, target in direct(a, b).items():
                w = Work()
                h = Scalar(m)
                self.assertEqual(h.value((a, b), w), target)
                self.assertEqual(w.bins, len(set(a + b)))
                self.assertEqual(w.active, int(target != 0))
                for pair in ((None, b), (a, None), (None, None)):
                    self.assertEqual(h.value(pair, w), 0.)
                self.assertEqual(w.report()["visits"], 64)
        for bad in ([bytes(16)]*2, (bytes(17), bytes(16)), (bytes([96])*16, None)):
            with self.assertRaises(ValueError):
                counts(bad)

    def test_average_over_role_assignments(self):
        # A single repeated ID in a pool of 32. All unordered position pairs
        # are equally likely after balanced reassignment.
        signed = []
        for i, j in combinations(range(32), 2):
            sequence = bytearray(range(32))
            sequence[i] = sequence[j]
            pair = bytes(sequence[:16]), bytes(sequence[16:])
            c, w, bins = counts(pair)
            self.assertEqual((c+w, bins), (1, 31))
            signed.append((c-w)/4.)
        self.assertAlmostEqual(fsum(signed)/len(signed), Scalar("pooled").value(pair))

    def test_replacements(self):
        a, b = bytes(range(16)), bytes(range(16, 32))
        x, y = bytes([51])+a[1:], bytes([51])+b[1:]
        z = a[:1]+bytes([51])+a[2:]
        self.assertEqual(displacement((a, a), (x, x)), ("same", 0))
        self.assertEqual(displacement((a, b), (x, y)), ("different", -2))
        self.assertEqual(displacement((a, a), (x, z)), ("different", 2))
        self.assertEqual(displacement((a, b), (x, b)), ("unequal_additions", None))
        self.assertEqual(displacement((None, b), (x, y)), ("missing", None))

    def test_gradient_against_gram_matrix(self):
        rows = [pages(i) for i in range(5)]
        targets = (6, 11, 19, 11)
        for mode in MODES:
            h = Scalar(mode)
            xs = [direct(a, b)[mode] for a, b in rows]
            logits = [[0.]*96 for _ in rows]
            for _ in range(2):
                probabilities = []
                for z in logits[:4]:
                    values = [exp(x-max(z)) for x in z]
                    probabilities.append([v/fsum(values) for v in values])
                h.update(rows[:4], targets)
                for j, pair in enumerate(rows):
                    for k, observed in enumerate(h(pair)):
                        logits[j][k] += fsum((int(k == y)-probabilities[i][k])*(1+xs[i]*xs[j])
                                             for i, y in enumerate(targets))
                        self.assertAlmostEqual(observed, logits[j][k], places=10)
            self.assertEqual(h.steps, 2)
            self.assertEqual(len(h.digest()), 64)
            if mode == "null":
                self.assertEqual(h.slope, [0.]*96)


class TestCapture(TestCase):
    def test_history_and_missed_location(self):
        prefixes = tuple(bytes([i])*16 + bytes(range(48)) for i in range(4))
        q = Quartet(tuple(x + bytes([95])*32 for x in prefixes), (3, 1, 2, 0), 7)
        with patch("pair_kernel.capture.direct", return_value=(1, 0)) as selector:
            data = capture([[(q, (1, 2))]], four=False)
            self.assertEqual([call.args[0] for call in selector.call_args_list],
                             [prefixes[i] for i in q.order])
        self.assertEqual(data.metadata["both_pages"], 0)
        self.assertEqual(tuple(x[1][0] for x in data.pages()), (0, 1, 2, 3))
        with patch("pair_kernel.capture.direct", return_value=(3, 0)), self.assertRaises(ValueError):
            lookup(prefixes[0])

    def test_synthetic_transfer(self):
        a, b = bytes(range(16)), bytes(range(16, 32))
        def panel(pair):
            return Panel([[[pair]*4]], [(2, 1)]*4, dict(rows=4))
        views = dict(fresh=panel((a, b)), common=panel((a[::-1], b[::-1])),
                     split=panel((a, b[2:]+b[:2])), unseen=panel((b, a)),
                     distractors=panel((bytes([51])+a[1:], bytes([51])+b[1:])))
        result = compare_views(views)
        self.assertEqual([result[k] for k in ("different", "matched_additions", "norm_lower")],
                         [4, 4, 4])
        views["unseen"].addresses[0] = (1, 2)
        with self.assertRaises(ValueError):
            compare_views(views)
        heads = {m: Scalar(m) for m in MODES}
        block, digests = score(heads, views["fresh"], four=False)
        self.assertEqual(digests, score(heads, views["split"], four=False)[1])
        self.assertEqual(block["gains"]["null"]["tied"], 1)
        self.assertEqual(block["scores"]["centered"]["correct"], 0)

    def test_template_holds_queries_and_archives_fixed(self):
        layouts = generate(0, "test-only")
        for group in layouts.values():
            for k, item in enumerate(group):
                self.assertEqual(len({x[-48:-32] for x in item.q.rows}), 1)
                for j, row in enumerate(item.q.rows):
                    self.assertEqual(row[:-48], group[0].q.rows[j ^ k][:-48])
                    self.assertLess(max(row), 90)
        self.assertEqual(Counter(layouts["unseen"][0].q.rows[0])[83], 2)

    def test_strict_recovery_criteria(self):
        data = {k: dict(rows=192, scores=dict(centered=dict(strict=97)),
                        gains={m: dict(mean=1.) for m in ("add", "null", "cross", "aligned", "pooled")})
                for k in ("split", "unseen", "distractors")}
        data["split"]["gains"]["aligned"]["mean"] = -1.
        self.assertTrue(screen(data)["recovered"])
        self.assertFalse(screen(data)["challenges"]["split"]["both_tables"])
        data["unseen"]["scores"]["centered"]["strict"] = 96
        self.assertFalse(screen(data)["recovered"])
        data["unseen"]["scores"]["centered"]["strict"] = 97
        data["distractors"]["gains"]["null"]["mean"] = 0.
        self.assertFalse(screen(data)["recovered"])
