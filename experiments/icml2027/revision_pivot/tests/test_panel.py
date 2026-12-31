"""Synthetic fixtures following only the published shape and slot rules."""

import json
import unittest
from collections import Counter
from hashlib import sha256
from itertools import product

import numpy as np

from revision_pivot import panel


def fingerprint(x, annotations):
    h = sha256(np.ascontiguousarray(x, dtype="<u4"))
    h.update(json.dumps(annotations, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


def fixture(domain="english", doc=23):
    rng = np.random.default_rng(doc)
    x = rng.integers(100, 9000, size=16384, dtype="<u4")
    x[-2048:] = x[-6144:-4096]
    early = rng.choice(np.arange(2, 32), 16, replace=False)
    late = rng.choice(np.arange(40, 78), 16, replace=False)
    marker = np.arange(100000, 100005 if domain == "english" else 100003)
    annotations = []
    for j in range(16):
        a, b = int(early[j]) * 128, int(late[j]) * 128
        key = np.arange(50000, 50008) + 8 * j
        old = np.arange(60000, 60004) + 8 * j
        latest = old + 4
        if j % 2:
            latest[0] = old[0]  # Four-token identity, not just a distinct first token.
        x[a : a + 12] = np.r_[key, old]
        x[b : b + 12] = np.r_[key, latest]
        cut = 14432 + 128 * j
        start = cut - 8 - len(marker)
        x[start : cut + 4] = np.r_[marker, key, latest]
        annotations.append(dict(evidence=[a, b], query_start=start, answer=(cut, cut + 4)))
    meta = dict(domain=domain, id=doc, task="update", fingerprint=fingerprint(x, annotations))
    return meta, x, annotations


class TestPivots(unittest.TestCase):
    def test_permutation_and_full_page_identity(self):
        meta, x, ann = fixture()
        before = x.copy()
        baseline = panel.original(meta, x, ann)
        world0, world1 = panel.build(meta, x, ann)
        expected = {v // 16 for item in ann for v in item["evidence"]}
        self.assertEqual(len(set(w.fingerprint for w in (baseline, world0, world1))), 3)
        self.assertEqual([w.index for w in (baseline, world0, world1)], [-1, 0, 1])
        np.testing.assert_array_equal(x, before)
        np.testing.assert_array_equal(baseline.tokens, x)
        for w in (world0, world1):
            self.assertFalse(w.tokens.flags.writeable)
            self.assertEqual({i for row in w.labels for i in (row.earlier, row.later)}, expected)
            self.assertEqual(
                sorted(map(bytes, w.tokens.reshape(-1, 16))), sorted(map(bytes, x.reshape(-1, 16)))
            )
            changed = np.flatnonzero(np.any(w.tokens.reshape(-1, 16) != x.reshape(-1, 16), axis=1))
            self.assertTrue(set(changed) <= expected)
            np.testing.assert_array_equal(w.tokens[14336:], x[14336:])
        pages0, pages1 = (w.tokens.reshape(-1, 16) for w in (world0, world1))
        pivots = {row.pivot for row in world0.labels}
        self.assertEqual(len(pivots), 16)
        self.assertEqual(set(np.flatnonzero(np.any(pages0 != pages1, axis=1))), expected - pivots)
        for original, a, b in zip(baseline.labels, world0.labels, world1.labels, strict=True):
            self.assertIsNone(original.pivot)
            self.assertEqual(original.answer, original.announcement)
            self.assertEqual(a.pivot, b.pivot)
            self.assertEqual((a.old, a.answer), (b.answer, b.old))
            self.assertNotEqual(a.answer, b.answer)
            self.assertEqual(a.pivot == a.earlier, b.pivot == b.later)
            src = original.later if a.pivot_original_latest else original.earlier
            np.testing.assert_array_equal(pages0[a.pivot], x.reshape(-1, 16)[src])
            for row, pages in ((a, pages0), (b, pages1)):
                self.assertLess(row.earlier, row.later)
                self.assertGreater(row.query_start - 16 * row.later, 4096)
                self.assertEqual(tuple(pages[row.earlier, 8:12]), row.old)
                self.assertEqual(tuple(pages[row.later, 8:12]), row.answer)
                self.assertEqual(tuple(pages[row.later, :8]), tuple(x[row.cut - 8 : row.cut]))
                bounds = (2, 31) if row.band == "early" else (40, 77)
                self.assertTrue(bounds[0] * 8 <= row.earlier < row.later <= bounds[1] * 8)

    def test_counterbalance_within_half_and_first_query(self):
        expected = Counter(product(("early", "late"), (True, False), (True, False)))
        first = []
        for domain, doc in product(panel.LANGUAGES, panel.DOCS):
            original, switched = panel.build(*fixture(domain, doc))
            for world in (original, switched):
                for half in (world.labels[:8], world.labels[8:]):
                    cells = [(r.band, r.pivot == r.later, r.pivot_original_latest) for r in half]
                    self.assertEqual(Counter(cells), expected)
                    self.assertEqual(sum(r.answer == r.announcement for r in half), 4)
                self.assertEqual([r.j for r in world.labels if r.first], [0])
            row = original.labels[0]
            first.append((row.band, row.pivot == row.later, row.pivot_original_latest))
        self.assertEqual(Counter(first), expected)

    def test_no_future_exposure_and_common_prior_announcements(self):
        meta, x, ann = fixture("chinese", 27)
        baseline = panel.original(meta, x, ann)
        w0, w1 = panel.build(meta, x, ann)
        for w in (baseline, w0, w1):
            for j, row in enumerate(w.labels):
                real = panel.prefix(w, j)
                control = panel.prefix(w, j, control=True)
                d = row.cut - row.query_start - 8
                for branch in (real, control):
                    self.assertEqual(len(branch), row.cut)
                    self.assertIs(type(branch.base), bytes)
                    self.assertEqual(len(branch.base), row.cut * 4)
                    with self.assertRaises(ValueError):
                        branch.flags.writeable = True
                    np.testing.assert_array_equal(branch[: row.cut - 32], w.tokens[: row.cut - 32])
                    np.testing.assert_array_equal(branch[-8:], x[row.cut - 8 : row.cut])
                    for past in w.labels[:j]:
                        self.assertEqual(tuple(branch[past.cut : past.cut + 4]), past.announcement)
                np.testing.assert_array_equal(real, w.tokens[: row.cut])
                np.testing.assert_array_equal(real[-32 : -32 + d], control[-8 - d : -8])
                np.testing.assert_array_equal(real[-8 - d : -8], control[-32 : -32 + d])
                np.testing.assert_array_equal(np.sort(real[-32:]), np.sort(control[-32:]))
                self.assertFalse(np.array_equal(control, real))
        changed = x.copy()
        changed[-1] += 1
        other = panel.build(dict(meta, fingerprint=fingerprint(changed, ann)), changed, ann)
        for left, right in zip((w0, w1), other, strict=True):
            self.assertNotEqual(left.fingerprint, right.fingerprint)
            self.assertEqual(left.labels, right.labels)
            np.testing.assert_array_equal(panel.prefix(left, 0), panel.prefix(right, 0))

    def test_canonical_order_is_identity_stable(self):
        worlds = panel.build(*fixture())
        for j in range(16):
            orders = []
            for w in worlds:
                row = w.labels[j]
                prefix = panel.prefix(w, j)
                pair = [row.earlier, row.later]
                ordered = panel.canonical(prefix, pair)
                self.assertEqual(ordered, panel.canonical(prefix, pair[::-1]))
                self.assertEqual(ordered, panel.canonical(panel.prefix(w, j, True), np.array(pair)))
                self.assertEqual(set(ordered), set(pair))
                contents = [prefix.reshape(-1, 16)[i].tobytes() for i in ordered]
                self.assertEqual(contents, sorted(contents, key=lambda x: sha256(x).digest()))
                orders.append(contents)
            self.assertEqual(orders[0], orders[1])
        for bad in ([-1, 2], [2, 2], [0, len(prefix) // 16 - 1], [True, 2], [1, 3.0], [1], None):
            with self.assertRaises(ValueError):
                panel.canonical(prefix, bad)

    def test_reject_wrong_metadata_alignment_and_semantics(self):
        meta, x, ann = fixture()
        for bad in (dict(meta, task="math"), dict(meta, id=21), dict(meta, fingerprint="invalid")):
            with self.assertRaises(ValueError):
                panel.build(bad, x, ann)
        for kind in ("key", "answer", "slot", "prompt", "donor", "descriptor"):
            m, t, a = fixture()
            first = a[0]
            cut = first["answer"][0]
            if kind == "key":
                t[first["evidence"][1]] += 1
            elif kind == "answer":
                t[cut] += 1
            elif kind == "slot":
                first["evidence"][0] += 16
            elif kind == "prompt":
                first["query_start"] = cut - 8
            elif kind == "donor":
                t[cut - 32 : cut - 27] = t[cut - 13 : cut - 8]
            else:
                t[cut - 10] += 1
            m["fingerprint"] = fingerprint(t, a)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                panel.build(m, t, a)
