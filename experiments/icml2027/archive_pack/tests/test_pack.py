"""Generated closed prefixes only. The clustering oracle uses scalar Python arithmetic."""

import unittest

import numpy as np

from archive_pack import Packed, pack, payload_bytes, unpack, validate


def _add(values):
    total = 0.0
    for value in values:
        total += value
    return total


def _oracle(vectors, refinements=1):
    """Independent bisection on the nonzero columns, ranking with position as second key."""
    vectors = vectors.astype(np.float64).tolist()
    axes = range(len(vectors[0]))

    def mean(indices):
        return [_add(vectors[i][j] for i in indices) / len(indices) for j in axes]

    def split(indices):
        mid = len(indices) // 2
        origin = mean(indices)

        def distance(i):
            return _add((vectors[i][j] - origin[j]) * (vectors[i][j] - origin[j]) for j in axes)

        pivot = max(indices, key=lambda i: (distance(i), -i))
        direction = [vectors[pivot][j] - origin[j] for j in axes]
        for _ in range(refinements + 1):
            projection = {i: _add(vectors[i][j] * direction[j] for j in axes) for i in indices}
            ordered = sorted(indices, key=lambda i: (projection[i], i))
            low, high = sorted(ordered[:mid]), sorted(ordered[mid:])
            a, b = mean(low), mean(high)
            direction = [b[j] - a[j] for j in axes]
        return low, high

    labels = np.empty(128, dtype=np.int32)
    means = []
    for half in split(list(range(128))):
        for group in split(half):
            labels[group] = len(means)
            means.append(mean(group))
    return labels, np.array(means, dtype=np.float32)


def _round_words(values):
    """Compare discarded bits directly, independent of the packer's rounding bias."""
    bits = values.view(np.uint32)
    lower = bits & 65535
    upper = bits >> 16
    round_up = (lower > 32768) | ((lower == 32768) & (upper % 2 == 1))
    return (upper + round_up).astype(np.uint16)


def _blank(t=128):
    return np.zeros((t, 640), dtype=np.float32), np.zeros(t, dtype=np.float32)


class ArchiveTest(unittest.TestCase):
    def test_time_bytes_and_flat_absolute_indices(self):
        hidden, surprise = _blank(256)
        hidden[:, 0] = np.arange(256)
        packed = pack(hidden, surprise, "time")
        np.testing.assert_array_equal(packed.selectors, np.tile(np.repeat([0, 85, 170, 255], 8), 2))
        centers, ids, values = unpack(packed)
        self.assertEqual(centers.dtype, np.float32)
        self.assertEqual(ids.dtype, np.int32)
        self.assertEqual(values.dtype, np.float32)
        np.testing.assert_array_equal(ids, np.arange(256) // 32)
        # Above 128 the spacing is one. All four second-page ties round up to even.
        np.testing.assert_array_equal(centers[:, 0], [15.5, 47.5, 79.5, 111.5, 144, 176, 208, 240])
        self.assertFalse(np.any(centers[:, 1:]))

    def test_cluster_against_scalar_reference_one_refinement(self):
        hidden, surprise = _blank(256)
        rng = np.random.default_rng(77)
        hidden[:, :7] = rng.standard_normal((256, 7)).astype(np.float32)
        packed = pack(hidden, surprise, "cluster")
        _, ids, _ = unpack(packed)
        for page in range(2):
            part = slice(128 * page, 128 * (page + 1))
            rows = hidden[part, :7]
            labels, means = _oracle(rows)
            self.assertTrue(np.any(_oracle(rows, 0)[0] != labels))
            self.assertTrue(np.any(_oracle(rows, 2)[0] != labels))
            np.testing.assert_array_equal(ids[part], labels + page * 4)
            np.testing.assert_array_equal(
                packed.centers[4 * page : 4 * page + 4, :7], _round_words(means)
            )
        self.assertFalse(np.any(packed.centers[:, 7:]))

    def test_constant_and_collinear_ties(self):
        hidden, surprise = _blank()
        same = pack(hidden, surprise, "cluster")
        np.testing.assert_array_equal(unpack(same)[1], np.arange(128) // 32)
        # Tied extremes choose the first row at each split. After the initial
        # descending projection the children must be chronological again.
        hidden[:, 0] = np.arange(128) % 4
        packed = pack(hidden, surprise, "cluster")
        centers, ids, _ = unpack(packed)
        np.testing.assert_array_equal(centers[:, 0], [3, 2, 1, 0])
        np.testing.assert_array_equal(ids, np.tile([3, 2, 1, 0], 32))
        np.testing.assert_array_equal(packed.selectors, np.full(32, 0x1B))
        reverse = pack(hidden[::-1], surprise, "cluster")
        np.testing.assert_array_equal(unpack(reverse)[0][:, 0], [0, 1, 2, 3])

    def test_closed_page_independence_and_strides(self):
        rng = np.random.default_rng(98)
        hidden = rng.normal(size=(256, 640)).astype(np.float32)
        surprise = np.linspace(0, 16, 256, dtype=np.float32)
        hidden.flags.writeable = surprise.flags.writeable = False
        for mode in ("cluster", "time"):
            prefix = pack(hidden[:128], surprise[:128], mode)
            full = pack(hidden, surprise, mode)
            for a, b in zip(prefix, full, strict=True):
                np.testing.assert_array_equal(a, b[: len(a)])
            # Layout and surprise do not enter group formation.
            changed = pack(np.asfortranarray(hidden), surprise[::-1], mode)
            np.testing.assert_array_equal(changed.centers, full.centers)
            np.testing.assert_array_equal(changed.selectors, full.selectors)
            np.testing.assert_array_equal(changed.confidence, full.confidence[::-1])

    def test_chronological_fp64_folds_and_controls(self):
        hidden, surprise = _blank(256)
        huge = 2**60
        hidden[:4, 0] = [huge, 1, -huge, 3]
        hidden[:4, 1] = [huge, -huge, 1, 3]
        hidden[127:130, 2] = [huge, -huge, 3]
        hidden[:3, 3] = [2**25, 1, -(2**25)]
        grouped = unpack(pack(hidden, surprise, "time"))[0]
        np.testing.assert_array_equal(grouped[0, [0, 1, 3]], np.array([3, 4, 1]) / 32)
        for mode in ("global", "zero"):
            packed = pack(hidden, surprise, mode)
            self.assertEqual(packed.selectors.shape, (0,))
            centers, index, _ = unpack(packed)
            self.assertEqual(centers.shape, (1, 640))
            self.assertFalse(index.any())
            expected = np.array([3, 4, 3, 1]) / 256 if mode == "global" else np.zeros(4)
            np.testing.assert_array_equal(centers[0, :4], expected)

    def test_bf16_ties_and_fp32_intermediate(self):
        hidden, surprise = _blank()
        words = np.array(
            [
                0x3F808000,
                0x3F818000,
                0xBF808000,
                0xBF818000,
                0x00008000,
                0x00018000,
                0x3F807FFF,
                0x3F808001,
                0x80000000,
                0x3F808000,
            ],
            dtype=np.uint32,
        )
        hidden[:, : len(words)] = words.view(np.float32)
        # The mean lies just above the BF16 midpoint but rounds to the exact
        # midpoint in FP32. Direct FP64 to BF16 would give the wrong word.
        hidden[0, 9] = hidden[0, 7]
        packed = pack(hidden, surprise, "time")
        expected = np.array([0x3F80, 0x3F82, 0xBF80, 0xBF82, 0, 2, 0x3F80, 0x3F81, 0x8000, 0x3F80])
        np.testing.assert_array_equal(packed.centers[0, :10], expected)
        np.testing.assert_array_equal(
            unpack(packed)[0].view(np.uint32), packed.centers.astype(np.uint32) * 65536
        )

    def test_confidence_all_codes_and_half_steps(self):
        hidden, surprise = _blank(256)
        surprise[:] = np.arange(256) * 16 / 255
        packed = pack(hidden, surprise, "zero")
        np.testing.assert_array_equal(packed.confidence, np.arange(256))
        np.testing.assert_array_equal(unpack(packed)[2], surprise)
        surprise[:255] = (np.arange(255) + 0.5) * 16 / 255
        expected = np.array([round(float(x) * 255 / 16) for x in surprise])
        self.assertTrue(np.any(expected != np.rint(surprise * np.float32(255 / 16))))
        self.assertEqual(expected[127], 128)
        for mode in ("time", "cluster", "global", "zero"):
            np.testing.assert_array_equal(pack(hidden, surprise, mode).confidence, expected)

    def test_payload_budget_without_large_allocation(self):
        for mode in ("time", "cluster", "global", "zero"):
            t = 384
            packed = pack(*_blank(t), mode)
            self.assertEqual(sum(a.nbytes for a in packed), payload_bytes(t, mode))
            expected = 506880 if mode in ("time", "cluster") else 13568
            self.assertEqual(payload_bytes(12288, mode), expected)
        for t in (0, 127, 129, -128, 128.0, True):
            with self.assertRaises(ValueError):
                payload_bytes(t, "time")

    def test_invalid_inputs(self):
        hidden, surprise = _blank()
        for h, s in (
            (hidden.astype(float), surprise),
            (hidden[:, :-1], surprise),
            (hidden.ravel(), surprise),
            (hidden[:-1], surprise[:-1]),
            (hidden[:0], surprise[:0]),
            (hidden, surprise[:, None]),
            (hidden, surprise.astype(float)),
            (hidden, surprise[1:]),
        ):
            with self.assertRaises(ValueError):
                pack(h, s, "cluster")
        with self.assertRaises(ValueError):
            pack(hidden, surprise, "other")
        for bad in (np.inf, np.nan, -np.inf):
            hidden[-1, -1] = bad
            with self.assertRaises(ValueError):
                pack(hidden, surprise, "zero")
        hidden.fill(np.finfo(np.float32).max)
        with self.assertRaises(ValueError):
            pack(hidden, surprise, "time")
        hidden.fill(0)
        for bad in (-1e-9, 16.1, np.nan, np.inf):
            surprise[0] = bad
            with self.assertRaises(ValueError):
                pack(hidden, surprise, "time")

    def test_corruption_and_explicit_mode(self):
        packed = pack(*_blank(), "time")
        c, s, w = packed
        nan = c.copy()
        nan[1, 421] = 0xFFC1
        broken = s.copy()
        broken[9] ^= 1
        for malformed in (
            tuple(packed),
            Packed(c.astype(np.uint32), s, w),
            Packed(c[:, :-1], s, w),
            Packed(c[1:], s, w),
            Packed(nan, s, w),
            Packed(c, broken, w),
            Packed(c, s[:-1], w),
            Packed(c, s.astype(np.int8), w),
            Packed(c, s[:, None], w),
            Packed(c, s, w[:-1]),
            Packed(c, s, w.astype(np.int8)),
            Packed(c, s, w[:, None]),
        ):
            with self.assertRaises(ValueError):
                validate(malformed)
            with self.assertRaises(ValueError):
                unpack(malformed)
        permuted = packed._replace(selectors=s[::-1].copy())
        validate(permuted, "cluster")
        with self.assertRaises(ValueError):
            validate(permuted, "time")
        for mode in ("global", "zero", "other"):
            with self.assertRaises(ValueError):
                validate(packed, mode)
        singleton = pack(*_blank(), "global")
        singleton.centers[0, 0] = 0x3F80
        validate(singleton, "global")
        with self.assertRaises(ValueError):
            validate(singleton, "zero")


if __name__ == "__main__":
    unittest.main()
