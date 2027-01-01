"""Check exact exchanged coordinates, scoring lanes and joint control requirements."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

import short_endpoint as s
import short_reader_262 as earlier


class Geometry(TestCase):
    def test_scopes_and_exchange(self):
        row = np.arange(s.LONG, dtype=np.uint32) % 230000
        donor = row + 100
        base = np.full((2, 256), 3.2, dtype=np.float32)
        scopes = []

        def lookup(seq):
            scopes.append(seq.copy())
            return [()] * 256

        query = s.bind(s._one, _rows=lookup)
        result, counts = query(row, donor, base)
        np.testing.assert_array_equal(result[:, 0], base)
        self.assertEqual(counts, dict.fromkeys(earlier.COUNTS, 0))
        self.assertEqual([len(v) for v in scopes], [4096, 266240, 524288, 524288])
        np.testing.assert_array_equal(scopes[0], row[-4096:])
        np.testing.assert_array_equal(scopes[1], row[258048:])
        np.testing.assert_array_equal(scopes[2], row)
        np.testing.assert_array_equal(scopes[3][:258048], donor[:258048])
        np.testing.assert_array_equal(scopes[3][258048:], row[258048:])
        self.assertEqual(s.earlier.LENGTH, 262144)

    def test_nearest_replaced_and_guard_successor(self):
        obs = np.full(256, 13, np.uint32)
        rows = [[()] * 256 for _ in range(4)]
        rows[2][0] = ((258047, 13, 8),)
        rows[2][1] = ((258048, 13, 8),)
        self.assertEqual(524032 - 258047, 265985)
        counts = s._counts(rows, obs)
        self.assertEqual(counts["true_remote"], 1)
        self.assertEqual(counts["any_remote"], 1)
        self.assertEqual(counts["changed_exchange"], 2)
        rows[2][1] = ((524033, 13, 8),)
        with self.assertRaises(ValueError):
            s._counts(rows, obs)

    def test_authentic_524k_posting(self):
        # Random filler avoids a pathological number of identical four-grams.
        rng = np.random.default_rng(42)
        ids = rng.integers(0, 10000, s.LONG, dtype=np.uint32)
        suffix = np.arange(10000, 10005, dtype=np.uint32)
        ids[258043:258048] = suffix
        ids[524028:524033] = suffix
        partner = ids.copy()
        partner[258047] += 1
        result, counts = s.one(ids, partner, np.full((2, 256), 4.0, np.float32))
        self.assertGreater(counts["true_remote"], 0)
        self.assertGreater(counts["changed_buffer"], 0)
        self.assertGreater(counts["changed_exchange"], 0)
        self.assertLess(result[0, 3, 0], result[0, 4, 0])
        self.assertLess(result[0, 3, 0], result[0, 2, 0])

    def test_neural_paths_and_precision(self):
        local = np.full((40, 256), 1.0, np.float32)
        previous = np.full((40, 2, 256), 2.0, np.float64)
        previous[:, 1] = 3.0
        out = s.assemble(local, previous)
        np.testing.assert_equal(out[:, 0], 1.0)
        np.testing.assert_equal(out[:, 1], 3.0)
        previous[0, 1, 0] += 1e-10
        with self.assertRaises(ValueError):
            s.assemble(local, previous)
        with self.assertRaises(ValueError):
            s.assemble(local.astype(np.float64), previous.round())

    def test_decisions_require_joint_evidence(self):
        panel = list(range(40))
        base = np.full((40, 2, 256), 3.0, dtype=np.float32)
        anchors = np.full((40, 2), 3.0)

        def fake(i, j, n):
            self.assertEqual(i ^ 1, j)
            x = np.full((2, 5, 256), 3.0, dtype=np.float64)
            x[0, 3] = 2.0
            x[0, 4] = exchange
            return x, dict.fromkeys(earlier.COUNTS, 0)

        with patch.object(s, "one", side_effect=fake):
            for exchange, passed in ((3.0, True), (2.0, False), (1.0, False)):
                r = s.analyze(panel, base, anchors)
                self.assertIs(r["criteria"]["all_five"], passed)
                self.assertIs(r["criteria"]["useful_beyond_262k"], passed)
                self.assertNotIn("useful_beyond_131k", r["criteria"])
                self.assertEqual(r["bootstrap"]["draws"], 10000)
