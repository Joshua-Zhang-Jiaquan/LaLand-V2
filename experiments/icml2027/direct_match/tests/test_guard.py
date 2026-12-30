"""Invented pages and small causal histories for the fallback rule."""

import unittest

import numpy as np

from bridge_probe.conditional import ConditionalIndex
from bridge_probe.index import _hash, _pairs
from direct_match.guard import Match, decide


RUN = (11, 12, 13, 14, 15)
SIZE = 1 << 20
ZERO = np.broadcast_to(np.uint16(0), (SIZE,))
ONE = np.broadcast_to(np.uint16(1), (SIZE,))
NO = Match(False, False, 0)
YES = Match(True, True, 4)


def case(run=RUN, q=4, start=2):
    visible = np.arange(400, 416, dtype=np.int64)
    pages = np.arange(1000, 1032, dtype=np.int64).reshape(2, 16)
    proposals = np.arange(80, 84, dtype=np.int64)
    visible[q : q + len(run)] = run
    pages[0, start : start + len(run) + 4] = (*run, *proposals)
    return visible, pages, proposals


class GuardTest(unittest.TestCase):
    def test_alignment_offsets_page_order_and_relabeling(self):
        for q, start in ((0, 7), (4, 1), (11, 0)):
            visible, pages, proposals = case(q=q, start=start)
            for x in (visible, pages, proposals):
                x.flags.writeable = False
            for source in (pages, pages[::-1]):
                result = decide(visible, source, proposals, ONE)
                self.assertEqual(result, YES)
                self.assertEqual(tuple(map(type, result)), (bool, bool, int))
                relabeled = [(1 << 18) - 1 - x for x in (visible, source, proposals)]
                self.assertEqual(decide(*relabeled, ONE), YES)

    def test_count_ties_before_room_on_all_three_axes(self):
        visible, pages, proposals = case(q=0, start=0)
        for target in (visible, pages[0], pages[1]):
            original = target.copy()
            target[-5:] = RUN
            self.assertEqual(decide(visible, pages, proposals, ZERO), NO)
            target[:] = original
        pages[1, :9] = pages[0, :9]
        self.assertEqual(decide(visible, pages, proposals, ZERO), NO)

    def test_never_fall_back_to_a_shorter_alignment(self):
        visible, pages, proposals = case()
        # The stronger source has only three continuation slots.
        pages[1, 7:13] = visible[4:10]
        pages[1, 13:] = proposals[:3]
        self.assertEqual(decide(visible, pages, proposals, ZERO), NO)
        pages[1] = visible
        self.assertEqual(decide(visible, pages, proposals, ZERO), NO)

    def test_never_wrap_between_pages(self):
        visible, pages, proposals = case()
        for start in (13, 9):
            pages.fill(1234)
            pages.reshape(-1)[start : start + 9] = (*RUN, *proposals)
            self.assertEqual(decide(visible, pages, proposals, ZERO), NO)

    def test_partial_wrong_or_abstaining_proposals_do_not_probe(self):
        visible, pages, proposals = case()
        for j in range(4):
            p = proposals.copy()
            p[j] = -1
            self.assertEqual(decide(visible, pages, p, ZERO), NO)
        self.assertEqual(decide(visible, pages, proposals[::-1], ZERO), NO)
        visible.fill(1234)
        self.assertEqual(decide(visible, pages, proposals, ZERO), NO)

    def test_distinct_adjacent_pairs_before_hashing(self):
        for run in (RUN[:4], (2, 3, 4, 2, 3, 4, 2)):
            self.assertEqual(decide(*case(run), ZERO), NO)
        self.assertEqual(decide(*case((2, 3, 4, 5, 2, 3, 4)), ONE), YES)
        # These four distinct adjacent pairs include two in bucket zero.
        collision = (0, 0, 102157, 28543, 7)
        self.assertEqual(decide(*case(collision), ONE), Match(True, True, 3))

    def test_probe_each_matched_bucket_once_even_on_veto(self):
        args = case()
        codes = np.unique(_hash(_pairs(np.array(RUN, dtype=np.int64)), bits=20))
        self.assertEqual(len(codes), 4)
        counts = np.zeros(SIZE, dtype=np.uint16)
        counts[codes] = 1
        self.assertEqual(decide(*args, counts), YES)
        counts[codes[0]] = 2
        self.assertEqual(decide(*args, counts), Match(True, False, 4))
        counts[codes[-1]] = 0
        with self.assertRaises(ValueError):
            decide(*args, counts)

    def test_only_matched_historical_buckets_can_veto(self):
        visible, pages, proposals = case()
        older = np.arange(300, 316, dtype=np.int64)
        for inserted, expected in (((), YES), (RUN[:2], Match(True, False, 4))):
            older[: len(inserted)] = inserted
            ids = np.concatenate((older, pages.reshape(-1), visible))
            counts = ConditionalIndex().extend(ids).frequency
            counts.flags.writeable = False
            self.assertEqual(decide(visible, pages, proposals, counts), expected)

    def test_collision_depends_on_distinct_pages(self):
        # (0, 0) and (102157, 28543) occupy the same 20-bit bucket.
        visible, pages, proposals = case((0, 0, 1, 2, 3))
        pages[0, -2:] = (102157, 28543)
        history = np.concatenate((pages.reshape(-1), visible))
        counts = ConditionalIndex().extend(history).frequency
        self.assertEqual(decide(visible, pages, proposals, counts), YES)
        older = np.arange(300, 316, dtype=np.int64)
        older[-2:] = pages[0, -2:]
        counts = ConditionalIndex().extend(np.concatenate((older, history))).frequency
        self.assertEqual(decide(visible, pages, proposals, counts), Match(True, False, 4))

    def test_fail_closed_on_schema_or_range(self):
        args = (*case(), ONE)
        for i, x in enumerate(args):
            invalid = [None, x[None], x.astype(np.int32) if i != 3 else ZERO.view(np.int16)]
            if i != 3:
                invalid.extend((x.tolist(), x.astype(bool), x.astype(float)))
                for outside in (-2 if i == 2 else -1, 1 << 18):
                    bad = x.copy()
                    bad.flat[-1] = outside
                    invalid.append(bad)
            for value in invalid:
                with self.assertRaises(ValueError):
                    decide(*args[:i], value, *args[i + 1 :])


if __name__ == "__main__":
    unittest.main()
