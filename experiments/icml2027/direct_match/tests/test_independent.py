"""Synthetic prefix checks independent of the deployed guard and posting table."""

import unittest

import numpy as np

from direct_match.independent import reconstruct


KEY = (2, 5, 8, 11, 14)
ANSWER = (70, 71, 72, 73)
PAIR = (1, 5)
DECLINE = (False, False, 0)


def fixture(key=KEY, *, source=1, begin=3, visible=4, n=8):
    pages = np.repeat(np.arange(200, 200 + n, dtype=np.int64), 16).reshape(n, 16)
    pages[source, begin : begin + len(key) + 4] = key + ANSWER
    pages[-1, visible : visible + len(key)] = key
    return pages, np.array(ANSWER, dtype=np.int64)


class Reconstruction(unittest.TestCase):
    def check(self, pages, answer, expected, positions=PAIR):
        prefix = pages.reshape(-1)
        before = prefix.copy(), answer.copy()
        result = reconstruct(prefix, positions, answer)
        self.assertIs(type(result), tuple)
        self.assertEqual(tuple(map(type, result)), (bool, bool, int))
        self.assertEqual(result, expected)
        self.assertTrue(np.array_equal(prefix, before[0]))
        self.assertTrue(np.array_equal(answer, before[1]))

    def test_unequal_ages_shifts_and_lengths(self):
        for n in (4, 8, 1024):
            for begin, visible in ((0, 11), (7, 0), (2, 5)):
                pages, answer = fixture(n=n, begin=begin, visible=visible, source=n - 2)
                self.check(pages, answer, (True, True, 4), (0, n - 2))
                self.check(pages, answer, (True, True, 4), (n - 2, 0))
        pages, answer = fixture()
        pages.flags.writeable = answer.flags.writeable = False
        self.check(pages, answer, (True, True, 4))
        self.check(262143 - pages, 262143 - answer, (True, True, 4))

    def test_ties_count_source_page_and_both_offsets(self):
        pages, answer = fixture()
        pages[5, 11:] = KEY  # A competing run still ties when it has no continuation.
        self.check(pages, answer, DECLINE)
        pages, answer = fixture(begin=0)
        pages[1, 11:] = KEY
        self.check(pages, answer, DECLINE)
        pages, answer = fixture(visible=0)
        pages[-1, 8:13] = KEY
        self.check(pages, answer, DECLINE)

    def test_unique_stronger_match_blocks_shorter_valid_copy(self):
        pages, answer = fixture()
        pages[5, 10:] = pages[-1, 3:9]
        self.check(pages, answer, DECLINE)
        pages, answer = fixture()
        pages[5, :6] = pages[-1, 3:9]
        pages[5, 6:10] = answer[::-1]
        self.check(pages, answer, DECLINE)
        pages, answer = fixture(visible=0)
        pages[-1, 9:] = (3, 4, 3, 4, 3, 4, 3)
        pages[5, :7] = pages[-1, 9:]
        pages[5, 7:11] = answer
        self.check(pages, answer, DECLINE)

    def test_decline_on_abstention_wrong_order_and_repeated_pairs(self):
        pages, answer = fixture()
        for slot in range(4):
            proposal = answer.copy()
            proposal[slot] = -1
            self.check(pages, proposal, DECLINE)
        self.check(pages, answer[::-1], DECLINE)
        for key in (KEY[:4], (3, 7, 3, 7, 3, 7, 3)):
            self.check(*fixture(key), DECLINE)
        self.check(*fixture((3, 7, 3, 7, 5, 6)), (True, True, 4))

    def test_recount_excludes_visible_and_collapses_repetitions(self):
        pages, answer = fixture()
        pages[1, 12:14] = KEY[:2]
        pages[-1, 13:15] = KEY[:2]
        self.check(pages, answer, (True, True, 4))
        for replacement in (ANSWER, ANSWER[::-1]):
            pages[3, 1:10] = KEY + replacement
            self.check(pages, answer, (True, False, 4))
        pages[3] = 711
        pages[3, :2] = KEY[1:3]
        self.check(pages, answer, (True, False, 4))
        pages[3] = 711
        self.check(pages, answer, (True, True, 4))

    def test_hash_collision_within_and_across_pages(self):
        # Both (0, 0) and (102157, 28543) hit bucket zero. The latter IDs
        # are 21 times the opposite multipliers reduced modulo 2**20.
        pages, answer = fixture((0, 0, 13, 102157, 28543))
        self.check(pages, answer, (True, True, 3))
        pages[3, :2] = 0
        self.check(pages, answer, (True, False, 3))
        pages, answer = fixture((0, 0, 13, 15, 19))
        pages[4, 3:5] = 102157, 28543
        self.check(pages, answer, (True, False, 4))

    def test_no_match_continuation_or_bucket_can_span_pages(self):
        pages, answer = fixture()
        pages[1] = 311
        pages[1, -3:] = KEY[:3]
        pages[2, :6] = KEY[3:] + ANSWER
        self.check(pages, answer, DECLINE, (1, 2))
        pages, answer = fixture()
        pages[1] = 311
        pages[1, -7:] = KEY + ANSWER[:2]
        pages[2, :2] = ANSWER[2:]
        self.check(pages, answer, DECLINE, (1, 2))
        pages, answer = fixture()
        pages[2, -1], pages[3, 0] = KEY[:2]
        self.check(pages, answer, (True, True, 4))

    def test_invalid_shapes_ids_and_positions_fail_closed(self):
        pages, answer = fixture()
        prefix = pages.ravel()
        for wrong in (
            prefix.tolist(),
            pages,
            prefix.astype(np.int32),
            prefix[:32],
            prefix[:80],
            np.zeros(16416, dtype=np.int64),
            prefix - 1000,
            prefix + (1 << 18),
        ):
            with self.assertRaises(ValueError):
                reconstruct(wrong, PAIR, answer)
        for wrong in (
            [1, 5],
            (1,),
            (5, 5),
            (-1, 2),
            (7, 1),
            (1, 8),
            (True, 2),
            (np.int64(1), 2),
        ):
            with self.assertRaises(ValueError):
                reconstruct(prefix, wrong, answer)
        for wrong in (
            answer.tolist(),
            answer.astype(np.int32),
            answer[None],
            answer[:-1],
            answer - 80,
            answer + (1 << 18),
        ):
            with self.assertRaises(ValueError):
                reconstruct(prefix, PAIR, wrong)
