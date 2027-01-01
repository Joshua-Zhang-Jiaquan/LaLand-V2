"""Check both alternate crop starts and the trained-posterior comparison on generated IDs."""

import unittest
import numpy as np

from mass_floor.scoring import episode
from suffix_cache.index import Index
from suffix_cache import oracle


def postings(ids):
    index = Index(len(ids))
    for token in ids[:-256].tolist():
        index.append(token)
    rows = []
    for i in range(len(ids) - 256, len(ids)):
        row = index.lookup()
        if row != oracle._scan(ids[:i]):
            raise AssertionError("missing posting")
        rows.append(row)
        index.append(int(ids[i]))
    return rows


class Score(unittest.TestCase):
    def test_independent_control(self):
        rng = np.random.default_rng(42)
        for size, cut in ((4096, 0), (4900, 600), (5000, 1700), (5000, 4010)):
            x = rng.integers(8, size=size, dtype=np.uint32)
            x[:40] = x[-260:-220]
            for y in (rng.uniform(0.02, 15, size=256), np.linspace(0.01, 500, num=256)):
                v, error = episode(postings(x), cut, x, y, filtered=True)
                self.assertLess(max(error.values()), 2e-10)
                if cut == 0:
                    for k in (
                        "proposal",
                        "full",
                        "cap",
                        "half",
                        "uncapped",
                        "filtered",
                    ):
                        np.testing.assert_allclose(
                            v[k], v["buffer"], rtol=0, atol=2e-12
                        )
                    self.assertTrue(np.all(v["gap"] == 0))
                else:
                    self.assertTrue(np.any(v["gap"] > 0))
                    self.assertTrue(np.any(v["filtered"] != v["buffer"]))

    def test_sparse_history_mutated(self):
        rng = np.random.default_rng(11)
        ids = rng.integers(3, size=1340, dtype=np.uint32)
        rows = postings(ids)
        index = next(i for i, r in enumerate(rows) if r)
        p, y, l = rows[index][0]
        rows[index] = ((p, y + 1, l),) + rows[index][1:]
        with self.assertRaises(ValueError):
            episode(rows, 300, ids, np.ones(256))
