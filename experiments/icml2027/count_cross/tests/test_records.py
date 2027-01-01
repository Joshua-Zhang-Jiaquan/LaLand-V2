from copy import deepcopy
import unittest

import numpy as np

from count_cross.records import decode, encode, SHAPE, TOLERANCE


def example():
    raw = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE) / 100
    old = np.zeros((2, 18, 8, 32), dtype=np.float32)
    for swap, at in enumerate((8, 15)):
        old[:, at : at + 2] = raw[:, swap, 0]
    earlier = raw.copy()
    earlier[:, :, 2] = 0
    audits = [
        dict(
            verified_primary=True,
            verified_pages=True,
            mutations_checked=1,
            background_min=98000,
            background_max=130992,
            mass_min=0.5,
            mass_max=1.5,
            split_max_abs=0.1,
            split_max_scaled=TOLERANCE,
        )
        for _ in range(4)
    ]
    return raw, (old,), earlier, audits


class CountRecords(unittest.TestCase):
    def test_roundtrip(self):
        raw, old, prev, audits = example()
        for i in (0, 1, 3, 35):
            meta = audits if i in (0, 3) else []
            out, tests = decode(i, encode(i, raw, meta), old, prev)
            self.assertEqual(tests, meta)
            self.assertEqual(out.tobytes(), raw.tobytes())

    def test_cell_identity(self):
        raw, old, prev, audits = example()
        for cell in (0, 1, 3):
            for swap in range(2):
                for channel in range(2):
                    new = raw.copy()
                    new[1, swap, cell, channel, 3, 17] += 0.1
                    with self.assertRaises(ValueError):
                        decode(0, encode(0, new, audits), old, prev)
        old[0][0, 15, 5, 1] += 1
        with self.assertRaises(ValueError):
            decode(0, encode(0, raw, audits), old, prev)

    def test_audit(self):
        raw, old, prev, audits = example()
        for name, value in (
            ("verified_primary", 1),
            ("background_min", 65232),
            ("mass_max", float("inf")),
            ("split_max_scaled", TOLERANCE * 2),
            ("reset_invariant", True),
            ("mutations_checked", 0),
        ):
            bad = deepcopy(audits)
            bad[1][name] = value
            with self.assertRaises(ValueError):
                decode(3, encode(3, raw, bad), old, prev)
        for bad in ([], audits[:3], audits * 2):
            with self.assertRaises(ValueError):
                decode(3, encode(3, raw, bad), old, prev)
        for bad in (-1.0, np.nan, np.inf):
            raw[1, 1, 2, 1, 7, 31] = bad
            with self.assertRaises(ValueError):
                decode(3, encode(3, raw, audits), old, prev)
