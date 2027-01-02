"""Generated shared runs and a position-centred third oracle."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from interruption_repeats import spans


def blank():
    return np.zeros(12_288, "<u4"), np.arange(248_070-256, 248_070, dtype="<u4")


def centered(opening, target):
    """Try each alignment of each target token, expanding in both directions."""
    words, query = opening.tolist(), target.tolist()
    locations = {}
    for j, word in enumerate(words):
        locations.setdefault(word, []).append(j)
    levels = []
    for i, word in enumerate(query):
        best = 0
        for j in locations.get(word, []):
            left, right = 0, 1
            while (left < min(i, j)
                   and query[i-left-1] == words[j-left-1]):
                left += 1
            while (i+right < len(query) and j+right < len(words)
                   and query[i+right] == words[j+right]):
                right += 1
            best = max(best, left + right)
            if best >= 32:
                break
        levels.append(max(k for k in (0, 1, 2, 5, 17, 32) if k <= best))
    return np.asarray(levels, np.uint8)


class SpanTests(unittest.TestCase):
    def check(self, opening, target, expected):
        result = spans.classify(opening, target)
        self.assertIs(type(result), np.ndarray)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (256,))
        assert_array_equal(result, expected)

    def test_all_threshold_edges_and_entire_interior(self):
        opening, target = blank()
        expected = np.zeros(256, np.uint8)
        pos = 0
        for j, (length, level) in enumerate(((1, 1), (2, 2), (4, 2), (5, 5), (16, 5),
                                             (17, 17), (31, 17), (32, 32), (33, 32), (64, 32))):
            opening[j*100:j*100+length] = target[pos:pos+length]
            expected[pos:pos+length] = level
            pos += length+1
        opening[-17:] = target[-17:]
        expected[-17:] = 17
        self.check(opening, target, expected)

    def test_all_zero_full_match_and_no_match(self):
        opening, target = blank()
        self.check(opening, target, 0)
        target[:] = 0
        self.check(opening, target, 32)
        target[12] = 1
        expected = np.full(256, 32, np.uint8)
        expected[:12], expected[12] = 5, 0
        self.check(opening, target, expected)

    def test_overlapping_runs_and_the_same_run_at_disjoint_targets(self):
        opening, target = blank()
        opening[:32] = target[12:44]
        opening[100:117] = target[39:56]
        opening[120:125] = target[54:59]
        target[180:212] = target[12:44]
        expected = np.zeros(256, np.uint8)
        expected[12:44], expected[44:56], expected[56:59] = 32, 17, 5
        expected[180:212] = 32
        self.check(opening, target, expected)
        self.check(opening[::-1], target[::-1], expected[::-1])

    def test_no_wrap_in_either_segment_or_join_across_them(self):
        opening, target = blank()
        opening[-16:], opening[:16] = target[100:116], target[116:132]
        opening[1000:1016], opening[1016:1032] = target[-16:], target[:16]
        expected = np.zeros(256, np.uint8)
        expected[:16] = expected[-16:] = expected[100:132] = 5
        self.check(opening, target, expected)
        opening, target = blank()
        opening[-4:] = target[20:24]
        target[0] = target[24]
        expected[:] = 0
        expected[20:24] = 2
        self.check(opening, target, expected)

    def test_byte_substring_at_wrong_alignment_is_never_an_id(self):
        opening, target = blank()
        opening[:] = 256
        target[:] = 1
        self.assertIn(target.tobytes(), opening.tobytes())
        self.check(opening, target, 0)

    def test_synthetic_random_independent_two_sided_alignment(self):
        rng = np.random.default_rng(1721)
        for vocab in (13, 388, 248070):
            opening = rng.integers(vocab, size=12_288, dtype="<u4")
            target = rng.integers(vocab, size=512, dtype="<u4")[::2]
            target[:19] = opening[-19:]
            target[35:80] = opening[400:445]
            target[-7:] = opening[:7]
            opening.setflags(write=False)
            target.setflags(write=False)
            self.check(opening, target, centered(opening, target))

    def test_retrospective_label_depends_on_later_targets(self):
        opening, target = blank()
        opening[:32] = target[:32]
        self.assertEqual(spans.classify(opening, target)[0], 32)
        target[31] = 15
        self.assertEqual(spans.classify(opening, target)[0], 17)

    def test_reject_malformed_inputs(self):
        opening, target = blank()
        for x in (opening, target):
            high = x.copy()
            high[-1] = 248070
            for bad in (x.tolist(), x[:-1], x[None, :], x.astype(">u4"), x.astype("i4"),
                        x.astype("u8"), np.ma.array(x), high):
                with self.assertRaises(ValueError):
                    spans.classify(bad, target) if x is opening else spans.classify(opening, bad)

    def test_fail_closed_on_reference_disagreement(self):
        opening, target = blank()
        with patch.object(spans, "_windows", return_value=np.ones(256, np.uint8)) as audit:
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "disagreement"):
                    spans.classify(opening, target)
            self.assertEqual(audit.call_count, 2)
