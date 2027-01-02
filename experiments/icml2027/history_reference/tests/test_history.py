"""Generated comparisons against registered online and Decimal implementations."""

import math
import unittest

import numpy as np

from backoff_state import EMPTY, lookup
from calibrated_cache import State
from calibrated_cache.reference import products
from history_reference import _scan, losses
from suffix_cache.index import Index


def generated():
    rng = np.random.default_rng(42)
    ids = rng.integers(0, 8, size=16384, dtype=np.uint32)
    # The first exact continuation is available only in the longer index.
    phrase = np.arange(10000, 10032, dtype=np.uint32)
    ids[64:96] = phrase
    ids[-272:-240] = phrase
    ids[-150:-148] = (248069, 247999)  # Novel IDs, then previously unseen keys.
    ids[-36:] = 0  # Overlapping repeated runs.
    return ids


class CrossedHistory(unittest.TestCase):
    def compare(self, ids, nll, history):
        got = losses(ids, nll, history)
        self.assertEqual(got.dtype, np.float64)
        self.assertEqual(got.shape, (256,))
        self.assertTrue(np.isfinite(got).all() and (got >= 0).all())
        # These two deployed indexes occur only in the generated tests.
        x = ids[-history:]
        exact = Index(history)
        for word in x[:-256].tolist():
            exact.append(word)
        short = lookup.Index(x[:-256])
        state = State()
        rows, groups, online = [], [], []
        gates = set()
        for j, pos in enumerate(range(len(x) - 256, len(x))):
            self.assertEqual((exact.position, short.position), (pos, pos))
            row = exact.lookup()
            group = EMPTY if row else short.lookup()
            self.assertEqual(_scan(x[:pos]), (row, group))
            rows.append(row)
            groups.append(group)
            forecast = state.predict(row, group, pos)
            gates.add(forecast.gate)
            y = int(x[pos])
            value, state = forecast.observe(y, float(nll[j]))
            online.append(value)
            exact.append(y)
            short.append(y)
        ref = products(x[-256:].tolist(), nll.tolist(), rows, groups)
        self.assertEqual(state.step, 256)
        for target in (online, [item[0] for item in ref]):
            np.testing.assert_allclose(got, target, atol=2e-11, rtol=0)
        return got, gates

    def test_four_views_against_registered_index_and_products(self):
        ids = generated()
        ids.setflags(write=False)
        traces = [np.linspace(0.01, 12.0, 256), np.linspace(22.0, 0.23, 256)]
        results = {}
        for n, nll in zip((4096, 16384), traces, strict=True):
            nll.setflags(write=False)
            for h in (4096, 16384):
                result, gates = self.compare(ids, nll, h)
                self.assertEqual(gates, {0, 1, None})
                results[n, h] = result
            self.assertEqual(results[n, 4096][0], nll[0])
            self.assertLess(results[n, 16384][0], nll[0])
        for h in (4096, 16384):
            self.assertNotEqual(results[4096, h][0], results[16384, h][0])

    def test_recent_limit_precedes_extension_and_ties(self):
        prefix = []
        for i in range(6):
            prefix.extend([9 if i == 0 else 8, 1, 2, 3, 4, 100 + i])
        prefix.extend([9, 1, 2, 3, 4])
        row, group = _scan(np.array(prefix, dtype=np.uint32))
        self.assertEqual(group, EMPTY)
        self.assertEqual(row, ((35, 105, 4), (29, 104, 4), (23, 103, 4), (17, 102, 4)))
        row, _ = _scan(np.full(18, 1, dtype=np.uint32))
        self.assertEqual(row, ((17, 1, 16), (16, 1, 16), (15, 1, 15), (14, 1, 14)))
        self.assertEqual(_scan(np.arange(4, dtype=np.uint32)), ((), EMPTY))

    def test_competing_short_keys_and_first_visible_successor(self):
        prefix = np.array([5, 6, 7, 9, 99, 6, 7, 8, 7, 8, 88, 5, 6, 7], dtype=np.uint32)
        self.assertEqual(
            _scan(prefix), ((), (((9, 8), (7, 8), (3, 9)), ((7, 8), (3, 9)), ((3, 9),)))
        )
        # Short votes for 9 at widths 1, 2, 3 are 1/3, 1/2, 1.
        # Pooling gives 1/3, 5/12, then 17/24.
        ids = np.arange(16384, dtype=np.uint32) + 20000
        ids[-256 - len(prefix) : -256] = prefix
        ids[-256] = 9
        nll = np.full(256, math.log(100.0))
        observed, _ = self.compare(ids, nll, 4096)
        self.assertAlmostEqual(
            observed[0], -math.log(81 / 128 / 100 + 47 / 128 * 17 / 24), places=14
        )
        # An exact key may start at zero, but never before the retained crop.
        key = np.array([5, 6, 7, 8, 9, 14, 5, 6, 7, 8], dtype=np.uint32)
        self.assertEqual(_scan(key)[0], ((4, 9, 4),))
        self.assertEqual(_scan(key[1:])[0], ())

    def test_fixed_crop_and_prefix_edits(self):
        ids = generated()
        nll = np.full(256, 5.0)
        edited = ids.copy()
        edited[:-4096] = 2048
        np.testing.assert_array_equal(losses(edited, nll, 4096), losses(ids, nll, 4096))
        self.assertNotEqual(losses(edited, nll, 16384)[0], losses(ids, nll, 16384)[0])
        j = 123
        edited = ids.copy()
        edited[-256 + j :] = 222222
        changed = nll.copy()
        changed[j:] = 31.0
        for h in (4096, 16384):
            old = losses(ids, nll, h)
            new = losses(edited, changed, h)
            np.testing.assert_array_equal(old[:j], new[:j])
            self.assertNotEqual(old[j], new[j])
            self.assertEqual(_scan(ids[-h : -256 + j]), _scan(edited[-h : -256 + j]))
            np.testing.assert_array_equal(losses(ids, nll, h), old)

    def test_zero_and_underflowing_native_scores(self):
        ids = np.full(16384, 248069, dtype=np.uint32)
        nll = np.resize(np.array([0.0, 1e-10, 745.0, 2000.0]), 256)
        self.compare(ids, nll, 16384)
        # Maximal finite targets exercise the reference outside ordinary
        # Decimal product bounds, on both a hit and an offered miss.
        ids[-255] = 0
        nll[:] = np.finfo(np.float64).max
        result = losses(ids, nll, 4096)
        self.assertTrue(np.isfinite(result).all())
        self.assertAlmostEqual(result[0], -math.log(47 / 128))
        self.assertEqual(result[1], nll[1])

    def test_no_matching_prefix_passes_through_exactly(self):
        ids = np.arange(16384, dtype=np.uint32)
        ids[-1] = 248069
        nll = np.linspace(0.0, 10.0, 512)[::2]
        for h in (4096, 16384):
            np.testing.assert_array_equal(losses(ids, nll, h), nll)

    def test_reject_bad_shape_type_crop_and_values(self):
        ids = generated()
        nll = np.zeros(256, dtype=np.float64)
        for bad in (True, 4096.0, 8192, np.int64(4096)):
            with self.assertRaises(ValueError):
                losses(ids, nll, bad)
        for x in (ids[1:], ids.astype(np.int64), ids[None]):
            with self.assertRaises(ValueError):
                losses(x, nll, 16384)
        for x in (nll[:-1], nll.astype(np.float32), nll[:, None]):
            with self.assertRaises(ValueError):
                losses(ids, x, 4096)
        for bad in (-1.0, np.inf, np.nan):
            x = nll.copy()
            x[0] = bad
            with self.assertRaises(ValueError):
                losses(ids, x, 16384)
        for index in (0, -255):
            x = ids.copy()
            x[index] = 248070
            with self.assertRaises(ValueError):
                losses(x, nll, 16384)
