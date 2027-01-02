"""Generated edge cases for the descriptive decomposition and consistency checks."""
from copy import deepcopy
import unittest

import numpy as np

from history_profile import (bucket, costs, memory, summarize, GROUPS, VIEWS, METHODS,
                             WIDTH, CROP, N, CUT, MODELS)
from history_profile.verify import families, _partition
from width_trial import histories, offers
from width_trial.tests.test_width import offered, panel


class TestProfile(unittest.TestCase):
    def test_observed_only(self):
        ids = np.arange(WIDTH, dtype=np.uint32)
        i = WIDTH - N
        ids[i] = ids[i - CROP]
        ids[i+1] = ids[i + 1 - CROP - 2]
        ids[i+2] = ids[CUT]
        ids[i+4] = ids[i]
        ids[CUT-1] = ids[i-2]
        ids[i+5] = ids[CUT-1]
        ids[-1] = ids[CUT-2]
        actual = bucket(ids)
        self.assertEqual([GROUPS[j] for j in actual[:6]],
                         ["boundary", "far", "inside", "unseen", "inside", "inside"])
        self.assertEqual(GROUPS[actual[-1]], "far")
        ids[-1] = ids[i+3]
        np.testing.assert_array_equal(bucket(ids)[:-1], actual[:-1])
        self.assertEqual(GROUPS[bucket(ids)[-1]], "inside")
        for other in (ids.astype(np.int32), ids[1:], ids + 248070):
            with self.assertRaises(ValueError):
                bucket(other)

    def test_partition_and_missing_accuracy(self):
        rng = np.random.default_rng(654)
        nll, hit = {}, {}
        for k in VIEWS:
            names = (*METHODS, "lookup4") if k[1] == 16 else METHODS
            nll[k] = {q: rng.random((64, N)) for q in names}
            hit[k] = {q: rng.random((64, N)) > .5 for q in names}
        cross = {m: rng.random((64, N)) for m in MODELS}
        group = rng.integers(0, 3, size=(64, N), dtype=np.uint8)
        out = summarize(nll, hit, cross, group)
        self.assertEqual(len(out["effects"]), 12)
        for e in out["effects"]:
            _partition(e, 64*N)
            self.assertEqual(e["groups"]["unseen"]["contribution"], 0.)
            self.assertIsNone(e["groups"]["unseen"]["gain"])
            for d in e["domains"].values():
                _partition(d, 16*N)
            self.assertEqual(e["better"] is None, "C4_16" in (e["left"], e["right"]))
        e = out["effects"][0]
        v = nll["F1", 4]["native"] - nll["F1", 16]["native"]
        f = e["domains"]["math"]["groups"]["far"]
        keep = group[2::4] == 2
        self.assertAlmostEqual(f["gain"], v[2::4][keep].mean())
        self.assertAlmostEqual(f["contribution"], v[2::4][keep].sum() / 4096)
        e["groups"]["inside"]["contribution"] += .00001
        with self.assertRaises(ValueError):
            _partition(e, 64*N)
        group[1, 0] = 4
        with self.assertRaises(ValueError):
            summarize(nll, hit, cross, group)

    def test_cost_order_and_sizes(self):
        self.assertEqual(memory(16)["bf16_bytes"], 20 * (1 << 20))
        self.assertEqual(memory(4)["address_matrix_bytes"], 258 * 4096 * 4)
        self.assertEqual(memory(4)["prefix_positions"], (3840+4095)*128)
        stamps = [i*.1 for i in range(1, 65)]
        wall = {k: stamps for k in VIEWS}
        cpu = dict(wall)
        del cpu["F2", 16]
        rec = {k: [dict(index=i, all25_wall=10., all25_cpu=8.,
                       reader={r: dict(cpu=.2, seconds=.5) for r in ("calibrated", "lookup4")})
                   for i in range(64)] for k in VIEWS}
        out = costs(rec, wall, cpu)
        self.assertNotIn("native_with_features_cpu", out[-1]["clocks"])
        self.assertAlmostEqual(out[0]["clocks"]["native_with_features_cpu"]["median_seconds"], 3.25)
        self.assertNotIn("lookup4_cpu", out[2]["clocks"])
        rec["F1", 16].reverse()
        with self.assertRaises(ValueError):
            costs(rec, wall, cpu)
        rec["F1", 16].reverse()
        stamps[-1] = np.nan
        with self.assertRaises(ValueError):
            costs(rec, wall, cpu)

    def test_two_calibrated_families_agree(self):
        paths = panel()
        views, refs = offered()
        for (m, w), (x, _, _) in views.items():
            paths[m][f"C{w}_{w}"] = x["original"]
        main = histories(paths)
        trial = offers(views, refs)
        cases = families(main, trial)
        self.assertEqual([len(t) for t in cases], [16, 12])
        for field in ("mean", "hit_pp"):
            tampered = deepcopy(trial)
            tampered["effects"][-1][field] += .1
            with self.assertRaises(ValueError):
                families(main, tampered)
        main["checks"]["F2_useful_cost"] = not main["checks"]["F2_useful_cost"]
        with self.assertRaises(ValueError):
            families(main, trial)
