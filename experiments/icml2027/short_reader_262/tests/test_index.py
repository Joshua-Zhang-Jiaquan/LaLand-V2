"""Generated boundary, clipping, tie, numerical and causal checks."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from short_reader_262 import index as cache


def example():
    x = np.zeros(262144, dtype=np.uint32)
    x[-272:-256] = np.arange(100, 116)
    x[-256:] = np.arange(1000, 1256)
    p = np.full((2, 256), 0.25, dtype=np.float32)
    p[1] = 12.0
    return x, np.zeros_like(x), p


def posting(x, pos, value, length=16):
    x[pos - length : pos] = np.arange(116 - length, 116)
    x[pos] = value


class IndexTests(TestCase):
    def test_exact_boundary_and_posterior(self):
        x, partner, p = example()
        posting(x, 130815, x[-256])
        for v in (x, partner, p):
            v.flags.writeable = False
        scores, counts = cache.one(x, partner, p)
        self.assertEqual(scores.shape, (2, 5, 256))
        self.assertEqual(scores.dtype, np.float64)
        self.assertTrue(all(type(v) is int for v in counts.values()))
        # The next successor is inside the buffer but its key spans the cut.
        self.assertEqual(
            counts,
            dict(
                changed_local=2, changed_buffer=2, changed_exchange=2, any_remote=1, true_remote=1
            ),
        )
        for j in (0, 1, 2, 4):
            np.testing.assert_array_equal(scores[:, j], p)
        prob = np.exp(-p[:, 0].astype(np.float64))
        q = (1 + prob) / 2
        np.testing.assert_allclose(scores[:, 3, 0], -np.log((prob + q) / 2), rtol=0, atol=1e-13)
        # Posterior weight after the hit is q/(q+p). The next active cue misses.
        np.testing.assert_allclose(
            scores[:, 3, 1], p[:, 1] - np.log1p(-0.5 * q / (q + prob)), rtol=0, atol=1e-13
        )
        np.testing.assert_array_equal(scores[:, 3, 2:], p[:, 2:])

    def test_normalized_ties(self):
        x, partner, p = example()
        posting(x, 400, 3)
        posting(x, 139000, 3)
        posting(partner, 400, 4)
        scores, counts = cache.one(x, partner, p)
        # Two votes for 3 and one vote for 3 induce the same distribution.
        # Changing one to 4 changes that distribution despite equal target NLL.
        self.assertEqual(
            counts,
            dict(
                changed_local=1, changed_buffer=0, changed_exchange=1, any_remote=1, true_remote=0
            ),
        )
        np.testing.assert_array_equal(scores[:, 2], scores[:, 3])
        np.testing.assert_array_equal(scores[:, 3], scores[:, 4])

    def test_crop_clips_context_and_posting_limit(self):
        x, partner, p = example()
        posting(x, 130820, 6)
        posting(x, 260000, 7, 8)
        # The 16-token cue becomes only four tokens in the buffer.
        _, counts = cache.one(x, partner, p)
        self.assertEqual(
            counts,
            dict(
                changed_local=1, changed_buffer=1, changed_exchange=1, any_remote=0, true_remote=0
            ),
        )
        x, partner, p = example()
        # A longer match can be displaced by four more recent short keys.
        posting(x, 400, 6)
        for pos in (260000, 260050, 260100, 260150):
            posting(x, pos, 7, 4)
        _, counts = cache.one(x, partner, p)
        self.assertFalse(any(counts.values()))
        # A displaced correct match can still seed a new key one slot later.
        x[400] = x[-256]
        scores, counts = cache.one(x, partner, p)
        np.testing.assert_array_equal(scores[:, 2, 0], scores[:, 3, 0])
        self.assertEqual(counts["any_remote"], 1)
        self.assertEqual(counts["true_remote"], 0)
        self.assertEqual(counts["changed_buffer"], 1)

    def test_future_mutations_and_history_extremes(self):
        x, partner, p = example()
        x[400:672] = x[-272:]
        p[0, 0] = 0
        p[1, 0] = 1000
        original = cache.one(x, partner, p)[0]
        x[-173:] += 3000
        p[:, -173:] = 13
        partner[130816:] = 81
        altered = cache.one(x, partner, p)[0]
        np.testing.assert_array_equal(original[:, :, :83], altered[:, :, :83])
        self.assertTrue(np.isfinite(original).all())

    def test_invalid_and_unverified(self):
        x, partner, p = example()
        for a, b, v in (
            (x[:-1], partner, p),
            (x, partner.astype(np.int32), p),
            (x, partner, p[:1]),
            (x, partner, p.astype(np.float64)),
        ):
            with self.assertRaises(ValueError):
                cache.one(a, b, v)
        partner[100] = 248070
        with self.assertRaises(ValueError):
            cache.one(x, partner, p)
        partner[100] = 0
        for bad in (-1, np.inf, np.nan):
            p[1, 1] = bad
            with self.assertRaises(ValueError):
                cache.one(x, partner, p)
        posting(x, 260000, 3)
        with patch.object(cache.oracle, "_scan", return_value=()), self.assertRaisesRegex(
            ValueError, "scan"
        ):
            cache._rows(x[-4096:])
        rows = cache._rows(x[-4096:])
        for policy in range(3):
            base = p[0].astype(np.float64)
            damaged = cache.oracle._losses(base, rows, x[-256:])
            damaged[policy, -1] += 1
            with patch.object(
                cache.oracle, "_losses", return_value=damaged
            ), self.assertRaisesRegex(ValueError, "oracle"):
                cache._posterior(base, x[-256:], rows)
