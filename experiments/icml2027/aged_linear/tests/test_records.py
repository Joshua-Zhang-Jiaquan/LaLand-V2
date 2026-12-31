"""Private format, original-score and reset invariance checks on generated numbers."""

from copy import deepcopy
from unittest import TestCase
import numpy as np

from aged_linear.records import SHAPE, FLAGS, encode, decode


def example():
    vals = np.random.default_rng(8).random(SHAPE, dtype=np.float32)
    vals[:, 1, 2] = vals[:, 0, 2]
    source = np.zeros((2, 18, 8, 32), dtype=np.float32)
    source[:, 8:10] = vals[:, 0, 0]
    source[:, 15:17] = vals[:, 1, 0]
    checks = [
        dict(**dict.fromkeys(FLAGS, True), mutations_checked=1, background_min=65232,
             background_max=130992, mass_min=0.1, mass_max=5.0, split_max_abs=0.001,
             split_max_scaled=2e-7)
        for _ in range(4)
    ]
    return vals, (source,), checks


class TestRecords(TestCase):
    def test_all_expected_indices(self):
        x, previous, tests = example()
        for j, meta in ((0, tests), (3, tests), (1, []), (35, [])):
            value = encode(j, x, meta)
            data, audits = decode(j, value, previous)
            self.assertEqual(data.tobytes(), x.tobytes())
            self.assertEqual(audits, meta)

    def test_reject(self):
        x, previous, tests = example()
        record = encode(0, x, tests)
        for key, new in (("index", False), ("nll", ""), ("audits", tests[:-1])):
            with self.assertRaises(ValueError):
                decode(0, {**record, key: new}, previous)
        for key, new in (("mass_min", 0.0), ("split_max_scaled", 8e-6),
                         ("mass_max", float("nan")), ("verified_pages", 1),
                         ("background_min", 65231)):
            bad = deepcopy(record)
            bad["audits"][0][key] = new
            with self.assertRaises(ValueError):
                decode(0, bad, previous)
        for k in (0, 2):
            bad = x.copy()
            bad[1, 1, k, 0, 3, 0] += 1
            with self.assertRaises(ValueError):
                decode(0, encode(0, bad, tests), previous)
        bad = x.copy()
        bad[1, 1, 1, 0, 3, 0] = -0.5
        with self.assertRaises(ValueError):
            decode(0, encode(0, bad, tests), previous)
