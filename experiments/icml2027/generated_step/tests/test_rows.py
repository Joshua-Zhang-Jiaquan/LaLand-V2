"""Check synthetic update geometry, reproducibility and masks on one CPU thread."""

from collections import Counter
from hashlib import sha256
import json
import unittest

import numpy as np

from generated_step.rows import Generated


PINS = {
    (10883, False): "47725158446f985f2481a2ca91d0c854615da2d0a557fbe9d62495db1287a035",
    (11002, False): "e2655b54c9a712e7c09f7fcb32036290976bed8e9a2c1d46d51e4553ce2d302c",
    (10883, True): "8eabcc5c7a01736ed792f4a0a8f35387364974ff153343e4605e2a18c5304b18",
    (11002, True): "5dc31d2ffd35437c0e9f3cbb0aa1e99b1ea70ef591b4580132c757f93180f061",
}


class Rows(unittest.TestCase):
    def test_native_serial_rotation(self):
        for tiny, world, width, span in ((False, 8, 131072, 64), (True, 2, 256, 16)):
            counts = Counter()
            previous = set()
            for step in range(10883, 11003):
                data = Generated(step, tiny=tiny)
                rows = data.rows
                self.assertEqual((data.begin, data.width, len(rows)), (0, width, 2 * world))
                slots = Counter()
                linked = set()
                for rank in range(world):
                    # Native unpacked order. Both rows on a rank are serial.
                    for slot, row in enumerate(rows[rank::world]):
                        if not row["answers"]:
                            self.assertEqual(row, dict(task="plain", answers=[]))
                            continue
                        self.assertEqual(row, dict(task="linked", answers=[(width - span, width)]))
                        self.assertNotIn(rank, linked)
                        linked.add(rank)
                        slots[slot] += 1
                        counts[rank, slot] += 1
                self.assertEqual(len(linked), world // 2)
                self.assertTrue(previous.isdisjoint(linked))
                self.assertEqual(slots, {(step - 10883) // 2 % 2: 1} if tiny else {0: 2, 1: 2})
                previous = linked
            self.assertEqual(counts, {(r, s): 30 for r in range(world) for s in range(2)})

    def test_rows_and_commitment(self):
        for (step, tiny), pin in PINS.items():
            width, limit, span, source = (256, 96, 16, 32) if tiny else (131072, 248070, 64, 16384)
            data = Generated(step, tiny=tiny)
            header = dict(
                version="generated-step-v1", step=step, tiny=tiny,
                seed=42, width=width, rows=data.rows,
            )
            h = sha256((json.dumps(header, sort_keys=True, separators=(",", ":")) + "\n").encode())
            for index, row in enumerate(data.rows):
                ids, mask = data.get(index)
                self.assertEqual((ids.dtype, mask.dtype), (np.int64, np.bool_))
                for arr in (ids, mask):
                    self.assertEqual(arr.shape, (width,))
                    self.assertTrue(arr.flags.c_contiguous and arr.flags.writeable)
                self.assertTrue(16 <= ids.min() <= ids.max() < limit)
                rng = np.random.Generator(np.random.PCG64([42, step, index]))
                original = rng.integers(16, limit, size=width, dtype=np.int64)
                if row["task"] == "linked":
                    np.testing.assert_array_equal(ids[: -span - 8], original[: -span - 8])
                    np.testing.assert_array_equal(ids[-span - 8 :], original[source : source + 8 + span])
                    np.testing.assert_array_equal(mask.nonzero()[0], np.arange(width - span, width))
                else:
                    np.testing.assert_array_equal(ids, original)
                    self.assertFalse(mask.any())
                h.update(ids.astype("<i8").tobytes())
                h.update(mask.tobytes())
            self.assertEqual(h.hexdigest(), pin)
            self.assertEqual(data.digest(), pin)

    def test_order_and_mutation_isolation(self):
        data = Generated(10883, tiny=True)
        data.rows[0]["answers"].clear()
        for index in (3, 1, 0, 2):
            ids, mask = data.get(index)
            ids[:] = 0
            mask[:] = False
        self.assertEqual(data.digest(), PINS[10883, True])
        self.assertTrue(data.get(0)[1].any())

    def test_reject_wrong_cursor_and_mode(self):
        for value in (10882, 11003, 10883.0, True, "10883"):
            with self.assertRaises(ValueError):
                Generated(value)
        with self.assertRaises(ValueError):
            Generated(10883, tiny=1)
        for tiny, count in ((False, 16), (True, 4)):
            for index in (-1, count, False, 0.0):
                with self.assertRaises(IndexError):
                    Generated(10883, tiny=tiny).get(index)
