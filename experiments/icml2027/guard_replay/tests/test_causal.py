import unittest

import numpy as np
from suffix_cache.index import Index

from guard_replay import score, Witness


class Replay(unittest.TestCase):
    def setUp(self):
        self.seq = np.array(
            [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                1,
                2,
                3,
                4,
                5,
                9,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                1,
                2,
                3,
                4,
                5,
                9,
                2,
                3,
                4,
            ],
            np.int32,
        )
        self.bases = np.full((2, 2, 8), 3.0)
        ix = Index(len(self.seq))
        self.rows = []
        for j, k in enumerate(self.seq):
            if j >= len(self.seq) - 8:
                self.rows.append(ix.lookup())
            ix.append(int(k))

    def test_synchronous(self):
        a = score(self.seq, self.bases, self.rows, 6)
        self.assertTrue(np.all(a == a[0, 0]))
        # A different likelihood at the final target leaves earlier predictions unchanged.
        z = self.bases.copy()
        z[0, 0, -1] += 3.0
        b = score(self.seq, z, self.rows, 6)
        self.assertTrue(np.array_equal(a[..., :-1], b[..., :-1]))
        self.assertGreater(b[0, 0, -1], a[0, 0, -1])

    def test_mismatch(self):
        rows = [() for _ in self.rows]
        with self.assertRaises(ValueError):
            score(self.seq, self.bases, rows, 6)
        with self.assertRaises(ValueError):
            score(self.seq, self.bases, self.rows[:-1], 6)
        with self.assertRaises(ValueError):
            score(self.seq, self.bases.astype(np.float32), self.rows, 6)

    def test_lookup_order(self):
        w = Witness(Index(32), [()])
        with self.assertRaises(ValueError):
            w.append(11)
        w.lookup()
        with self.assertRaises(ValueError):
            w.lookup()
        w.append(11)
        with self.assertRaises(ValueError):
            w.lookup()
