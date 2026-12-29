"""These checks use invented arrays only. They do not open any score packet."""

import unittest

import numpy as np

from position_control import counts, views


def sample():
    q = np.arange(1, 17)
    a = np.arange(10, 26)
    b = np.r_[np.arange(40, 47), 16, np.arange(80, 88)]
    return q, np.stack([a, b]), np.array([22, 11])


class Placement(unittest.TestCase):
    def test_joint_boundary(self):
        x = sample()
        original = [v.copy() for v in x]
        rows, starts = views.batches([x])
        self.assertEqual(starts.tolist(), [[7, 8]])
        for k in range(4):
            q, t, p = rows[k][0]
            np.testing.assert_array_equal(q, x[0])
            np.testing.assert_array_equal(p, x[2])
            for j, start in enumerate(starts[0]):
                np.testing.assert_array_equal(t[j, :start], x[1][j, :start])
                np.testing.assert_array_equal(t[j, start:], np.roll(x[1][j, start:], k))
        for a, b in zip(original, x):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(rows[-1][0][:2], x[:2]):
            np.testing.assert_array_equal(views.relabel(a), b)

    def test_sentinels(self):
        q, t, p = sample()
        t[1] = -1
        p[1] = -1
        rows, start = views.batches([(q, t, p)])
        self.assertEqual(start.tolist(), [[7, 16]])
        self.assertTrue(all((r[0][1][1] == -1).all() for r in rows))
        np.testing.assert_array_equal(
            views.relabel(np.array([-1, -2, 0, 248069])), [-1, -2, 248069, 0]
        )

    def test_shared_across_pages_blocks_motion(self):
        q, t, p = sample()
        t[0, -1] = t[1, -1]
        rows, start = views.batches([(q, t, p)])
        self.assertEqual(start.tolist(), [[16, 16]])
        for r in rows[:4]:
            np.testing.assert_array_equal(t, r[0][1])

    def test_non_wrapping(self):
        q, t, p = sample()
        rows, start = views.batches([(q, t, p)])
        pairs = [z[0][1] for z in rows[:4]]
        for answer, elig in (
            ([17, 18, 19, 20], 4),
            ([20, 21, 22, 23], 2),
            ([22, 23, 24, 25], 0),
            ([80, -2, -2, -2], 4),
        ):
            self.assertEqual(views.eligible(q, pairs, np.array(answer), True, start[0]), elig)
        self.assertEqual(views.eligible(q, pairs, np.arange(80, 84), False, start[0]), 0)

    def test_malformed_id(self):
        for bad in (248070, -1, -2):
            q, t, p = sample()
            t[0, 0] = bad
            with self.assertRaises(ValueError):
                views.batches([(q, t, p)])

    def test_no_duplicate_targets(self):
        q, t, p = sample()
        t[0, 8] = 17
        rows, start = views.batches([(q, t, p)])
        self.assertEqual(
            views.eligible(
                q, [x[0][1] for x in rows[:4]], np.array([17, -2, -2, -2]), True, start[0]
            ),
            0,
        )


def hit(ok=True):
    return counts.outcome(ok, True, (False, True))


class CountTests(unittest.TestCase):
    def add(self, study, items, extent=4):
        tops = [[v] * 4 for v in range(4)]
        study.add("span", True, 4, extent, tops, items, True)

    def test_ceiling_enforced(self):
        with self.assertRaises(ValueError):
            self.add(counts.Study(), [hit(), hit(False), hit(), hit(False)])

    def test_ungated_correct_with_padding(self):
        x = counts.outcome(True, False, (False, False))
        self.assertTrue(x["target_hit"])
        self.assertFalse(x["complete_hit"])
        with self.assertRaises(ValueError):
            counts.outcome(True, False, (False, True))

    def test_views_and_transitions(self):
        no = hit(False)
        for k in range(4):
            raw = counts.Study()
            items = [no] * 4
            items[k] = hit()
            self.add(raw, items)
            for size, key in ((4, "four"), (2, "two")):
                group = raw.groups[key]["total"].export()
                self.assertEqual(group["success_counts"]["lookup_hit"]["once"], int(k < size))
                self.assertEqual(group["contrast"]["lookup_hit"]["loss"], int(k == 0))
                self.assertEqual(group["contrast"]["lookup_hit"]["win"], int(k == 1))
                self.assertEqual(group["rows"], 1)
            with self.assertRaises(ValueError):
                raw.export()

    def test_change_needs_movement(self):
        raw = counts.Study()
        with self.assertRaises(ValueError):
            raw.add("math", True, 1, 0, [[v] * 4 for v in range(4)], [hit(False)] * 4, False)
