"""Analytical episodes only. No trained model, text or external access."""
from copy import deepcopy
from math import log
import unittest
import numpy as np

from horizon_evidence import decisions, GROUPS
from horizon_evidence.score import (bounds, crop, effects, project, rebased, recipient,
                                    summarize_all)
from horizon_evidence.table import render, verify
from suffix_cache.engine import score


def fake():
    visible = ((), ((520207, 2, 16), (258077, 9, 12), (15, 8, 8)),
               ((258052, 2, 8), (80, 9, 15)), ((31, 4, 4),))
    full = tuple(visible[t % 4] for t in range(256))
    observed = np.arange(256, dtype=np.int64) % 11
    a = tuple(crop(row, 520192) for row in full)
    b = tuple(crop(row, 258048) for row in full)
    swap = tuple(rebased(row, 258048) for row in full)
    seq = (a, b, full, swap)
    old = np.full((2,5,256), log(11.), dtype=np.float64)
    for j, path in enumerate(seq, 1):
        old[0,j] = score(old[0,0], observed, path)[0][2]
    return seq, observed, old


class Controls(unittest.TestCase):
    def test_episode(self):
        rec = fake()
        x, count, error = recipient(*rec)
        self.assertEqual(x.shape, (3,7,256))
        self.assertEqual(count[0].tolist(), [64]*4)
        self.assertLess(error, 2e-9)
        self.assertTrue(np.array_equal(x[1], x[2]))
        self.assertFalse(np.array_equal(x[0], x[2]))
        self.assertEqual(rebased(((258052, 2, 8),), 258048), ((258052, 2, 4),))

    def test_refuse(self):
        rows, y, old = fake()
        broken = [*rows[0]]
        broken[1] = ()
        with self.assertRaises(ValueError):
            project([broken, *rows[1:3]], y, old[0,0])
        old[0, 3, 3] += .01
        with self.assertRaises(ValueError):
            recipient(rows, y, old)
        with self.assertRaises(ValueError):
            summarize_all([(rows, y, old)] * 39)

    def test_public_checks(self):
        x, count, e = recipient(*fake())
        batch = np.repeat(x[None], 40, 0)
        b = np.full((40, 2, 256), log(11.))
        self.assertFalse(effects(np.full_like(batch, log(11.)), b)["decisions"]["joint"])
        from horizon_evidence import DESIGN, PREVIOUS, VIEWS
        obj = dict(parent=PREVIOUS, design=DESIGN, oracle_max=e, seed=42,
                   histories=40, selection=False, targets=10240,
                   bins=dict(zip(VIEWS, (count*40).tolist(), strict=True)),
                   **effects(batch,b))
        self.assertIn("10,000", render(obj))
        for k in ("regret","count","decision","mass","gain","sign"):
            bad = deepcopy(obj)
            if k == "regret":
                bad["regret"]["intact"]["neural"]["largest"] = 1.
            if k == "count":
                bad["bins"]["exchanged"][0] -= 1
            if k == "decision":
                bad["decisions"]["joint"] = not bad["decisions"]["joint"]
            if k == "mass":
                bad["loss"]["neural_short"] += 1.
            if k == "gain":
                bad["contrasts"]["exchanged"]["bands"]["distance"][1] += .1
            if k == "sign":
                bad["contrasts"]["global"]["tied"] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                verify(bad)
        batch[0,1,-1,0] += 2.
        with self.assertRaises(ValueError):
            bounds(batch, b[:,0])

    def test_all_conditions(self):
        baseline = {}
        for g, members in GROUPS.items():
            for k in members:
                baseline.setdefault(k,dict(bands={}))["bands"][g] = [1.,2.]
        self.assertTrue(all(decisions(baseline).values()))
        for g, members in GROUPS.items():
            for k in members:
                x = deepcopy(baseline)
                x[k]["bands"][g][0] = 0.
                self.assertFalse(decisions(x)[g])
