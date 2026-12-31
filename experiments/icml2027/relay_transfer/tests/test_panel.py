"""Synthetic generator and label-boundary tests. No model or selector imports."""

import unittest
from collections import Counter
from dataclasses import replace

import numpy as np

from relay_transfer import panel


class TestPanel(unittest.TestCase):
    def test_registration_shape_balance_and_blindness(self):
        self.assertEqual(panel.registered(), panel.PIN)
        sizes, geometry, order = Counter(), Counter(), Counter()
        for prefix, l in panel.cases():
            self.assertEqual(prefix.shape, (16352,))
            self.assertEqual(prefix.dtype.str, "<i4")
            self.assertIs(type(prefix.base), bytes)
            self.assertFalse(prefix.flags.writeable)
            with self.assertRaises(ValueError):
                prefix.flags.writeable = True
            sizes[l.condition] += 1
            self.assertLess(max(l.anchor, l.reply, l.other_reply) * 16 + 16, 16352 - 4096)
            self.assertNotEqual((l.k, l.h), (8, 8))
            self.assertEqual(len({l.payload, l.other, l.foil, l.conflict}), 4)
            if l.condition in panel.NEGATIVES:
                self.assertEqual((l.answer, l.required, l.q, l.x), ((), (), 0, 0))
            else:
                self.assertEqual(l.required, (l.anchor, l.reply))
                self.assertEqual(l.answer, l.payload)
            if l.condition == "main":
                geometry[l.stratum] += 1
                order["close", abs(l.anchor - l.reply) < 128] += 1
                order["tail", bool(l.tail)] += 1
                order["foil", l.foil_page < l.reply] += 1
                order["conflict", l.conflict_page < l.reply] += 1
            order[l.condition, l.anchor < l.reply] += 1
        self.assertEqual(
            sizes, dict(main=128, gap=32, broken=32, ambiguous=32, crowd_early=8, crowd_late=8)
        )
        self.assertEqual(geometry, {i: 16 for i in range(8)})
        for c, count in sizes.items():
            self.assertEqual(order[c, True], count // 2)
        for name in ("close", "foil", "conflict"):
            self.assertEqual(order[name, True], 64)
        self.assertEqual(order["tail", True], 96)

    def test_crossover_exact_edits_and_independent_continuations(self):
        for family in range(32):
            main = {(l.q, l.x): (p, l) for p, l in panel.cases(family) if l.condition == "main"}
            self.assertEqual(list(main), [(0, 0), (1, 0), (0, 1), (1, 1)])
            for q in (0, 1):
                p, a = main[q, 0]
                swapped, b = main[q, 1]
                other, c = main[1 - q, 0]
                np.testing.assert_array_equal(p[: -a.k], other[: -a.k])
                self.assertTrue(np.all(p[-a.k :] != other[-a.k :]))
                self.assertEqual(a.anchor, b.anchor)
                self.assertEqual(a.reply, b.other_reply)
                self.assertEqual(a.answer, b.other)
                self.assertEqual(b.answer, c.answer)
                self.assertNotEqual(a.answer, b.answer)
                start = a.a_offset + a.k
                changed = np.flatnonzero(p != swapped)
                expected = sorted(
                    t * 16 + start + i for t in (a.anchor, c.anchor) for i in range(a.h)
                )
                np.testing.assert_array_equal(changed, expected)
                np.testing.assert_array_equal(np.sort(p), np.sort(swapped))
                # Independently identify the only complete suffix record and
                # the only other page carrying the next exact phrase.
                doc = p.reshape(-1, 16)
                key = tuple(p[-a.k :])

                def hits(tokens):
                    return [
                        (i, j)
                        for i, page in enumerate(doc[:-1])
                        for j in np.flatnonzero(page == tokens[0])
                        if tuple(page[j : j + len(tokens)]) == tokens
                    ]

                self.assertEqual(hits(key), [(a.anchor, a.a_offset)])
                bridge = tuple(doc[a.anchor, start : start + a.h])
                places = [(i, j) for i, j in hits(bridge) if i != a.anchor]
                self.assertEqual(places, [(a.reply, a.b_offset)])
                r, off = places[0]
                self.assertEqual(tuple(doc[r, off + a.h : off + a.h + 4]), a.answer)

    def test_negative_controls(self):
        for family in range(32):
            controls = {l.condition: (p, l) for p, l in panel.cases(family) if l.q == l.x == 0}
            p, main = controls["main"]
            for name in panel.NEGATIVES:
                altered, l = controls[name]
                np.testing.assert_array_equal(np.sort(p), np.sort(altered))
                np.testing.assert_array_equal(p[-32:], altered[-32:])
                doc = altered.reshape(-1, 16)
                anchor = doc[l.anchor]
                start = l.a_offset + l.k
                immediate = anchor[start : start + l.h]
                b = doc[l.reply, l.b_offset : l.b_offset + l.h]
                if name == "gap":
                    self.assertFalse(np.array_equal(b, immediate))
                    np.testing.assert_array_equal(b, anchor[start + 1 : start + l.h + 1])
                elif name == "broken":
                    np.testing.assert_array_equal(b[:-2], immediate[:-2])
                    np.testing.assert_array_equal(b[-2:], immediate[-2:][::-1])
                else:
                    conflict = doc[l.conflict_page, l.b_offset : l.b_offset + l.h + 4]
                    np.testing.assert_array_equal(b, conflict[:-4])
                    np.testing.assert_array_equal(conflict[-4:], l.conflict)
                    self.assertNotEqual(l.conflict, main.payload)

    def test_crowd_swap_and_strict_pair_support(self):
        self.assertEqual(sum(1 for _ in panel.cases(include_crowd=False)), 224)
        for family in panel.CROWD_FAMILIES:
            controls = {
                l.condition: (p.reshape(-1, 16), l)
                for p, l in panel.cases(family)
                if l.q == l.x == 0
            }
            early, l = controls["crowd_early"]
            late, _ = controls["crowd_late"]
            changed = np.flatnonzero(np.any(early != late, axis=1))
            self.assertEqual(len(changed), 8)
            self.assertLess(max(changed[:4]), min(l.anchor, l.reply))
            self.assertGreater(min(changed[4:]), max(l.anchor, l.reply))
            self.assertEqual(sorted(map(tuple, early[changed])), sorted(map(tuple, late[changed])))
            link = tuple(early[l.reply, l.b_offset : l.b_offset + l.h])
            pairs = set(zip(link, link[1:]))
            triples = set(zip(link, link[1:], link[2:]))
            for doc, positions in ((early, changed[:4]), (late, changed[4:])):
                complete = 0
                for pos in positions:
                    row = tuple(doc[pos])
                    complete += int(pairs <= set(zip(row, row[1:])))
                    self.assertFalse(triples & set(zip(row, row[1:], row[2:])))
                self.assertEqual(complete, 2)

    def test_reject_ambiguous_support_or_bad_metadata(self):
        p, l = next(panel.cases(1))
        doc = p.reshape(-1, 16)
        for source in (l.reply, l.anchor):
            altered = doc.copy()
            altered[2] = doc[source]
            with self.assertRaises(ValueError):
                panel.verify(altered.reshape(-1), l)
        # A duplicate bridge with no room for a reply is still ambiguous.
        altered = doc.copy()
        altered[0, -l.h :] = doc[l.reply, l.b_offset : l.b_offset + l.h]
        with self.assertRaises(ValueError):
            panel.verify(altered.reshape(-1), l)
        for bad in (
            replace(l, answer=l.foil),
            replace(l, q=1),
            replace(l, x=1),
            replace(l, condition="ambiguous"),
            replace(l, required=()),
            replace(l, stratum=7),
        ):
            with self.assertRaises(ValueError):
                panel.verify(p, bad)
        for prefix in (p[:-1], p.astype("int64"), -p):
            with self.assertRaises(ValueError):
                panel.verify(prefix, l)
        for family in (-1, 32, True):
            with self.assertRaises(ValueError):
                next(panel.cases(family))
