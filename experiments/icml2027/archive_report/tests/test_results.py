"""Synthetic targets and a separate frequency-based numerical replay."""

from copy import deepcopy
import json
import unittest

import numpy as np

from archive_report import PAIRS, PATHS, _checks, render, summarize, validate
from history_profile import GROUPS

NAMES = ("N4 C4_16 SX RL RA RP R16 D V W B Q Zero Global Time Cluster Swap "
         "TimeAll ClusterAll SwapAll").split()
ORDER = ("D-RA B-RP V-D W-D B-V B-W Q-D Zero-Global Global-Time Time-Cluster "
         "Swap-Cluster Time-TimeAll Cluster-ClusterAll TimeAll-ClusterAll SwapAll-ClusterAll "
         "RL-ClusterAll ClusterAll-RA ClusterAll-R16 SX-ClusterAll Q-Cluster").split()
DOMAINS = ("English", "Chinese", "math", "QA")


def generated():
    rng = np.random.default_rng(451)
    i, j = np.indices((64, 256))
    base = 3. + i / 512 + j / 4096
    step = (i + 64) / 16384 + (j % 4) / 131072
    scales = (6, 7, 8, 5, 0, 10, 1, 3, 6, 9, 12, 3.125, 8, 5, 5.5, 3.5, 8, 4, 2, 6)
    x = {k: base + t * step + rng.integers(-8, 9, (64, 1)) / 65536
         for k, t in zip(NAMES, scales, strict=True)}
    h = {k: (i + 3 * j + t) % 17 < 4 + t % 8 for t, k in enumerate(NAMES)}
    return x, h, rng.integers(4, size=(64, 256), dtype=np.uint8)


def reference(docs):
    # Compute resampled document weights by stratum in bounded blocks.
    rng = np.random.default_rng(177313)
    draws = np.empty((20000, 20))
    for i in range(0, len(draws), 250):
        slots = rng.integers(16, size=(250, 4, 16))
        ids = slots * 4 + np.arange(4)[None, :, None] + 64 * np.arange(250)[:, None, None]
        weights = np.bincount(ids.ravel(), minlength=250 * 64).reshape(250, 64)
        draws[i:i+250] = (weights @ docs) / 64
    center = docs.mean(0)
    sd = draws.std(axis=0, ddof=1)
    z = np.max(np.abs(draws - center) / sd, axis=1)
    critical = np.percentile(z, 95)
    bands = np.column_stack((center - critical * sd, center + critical * sd))
    return critical, bands, np.percentile(draws, [2.5, 97.5], axis=0).T


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.h, cls.m = generated()
        for a in (*cls.x.values(), *cls.h.values(), cls.m):
            a.setflags(write=False)
        cls.s = summarize(cls.x, cls.h, cls.m)

    def test_joint_replay(self):
        self.assertEqual(list(PATHS), NAMES)
        self.assertEqual([f"{a}-{b}" for a, b in PAIRS], ORDER)
        self.assertEqual(len(self.s["effects"]), 20)
        self.assertTrue(all(self.s["checks"].values()))
        docs = np.column_stack([(self.x[a] - self.x[b]).mean(1) for a, b in PAIRS])
        q, bands, point = reference(docs)
        self.assertAlmostEqual(self.s["critical"], q, places=11)
        for i, r in enumerate(self.s["effects"]):
            self.assertEqual((r["left"], r["right"]), PAIRS[i])
            self.assertEqual(r["mean"], docs[:, i].mean())
            self.assertTrue(np.allclose(r["simultaneous"], bands[i], rtol=0, atol=2e-14))
            self.assertTrue(np.allclose(r["pointwise"], point[i], rtol=0, atol=2e-14))

    def test_counts_across_every_group_and_domain(self):
        for row in self.s["losses"]:
            path = row["path"]
            self.assertEqual(row["mean"], self.x[path].mean())
            self.assertEqual(row["correct"], self.h[path].sum())
        for row, (a, b) in zip(self.s["effects"], PAIRS):
            diff = self.x[a] - self.x[b]
            hit = self.h[b].astype(int) - self.h[a]
            for i, name in enumerate((*DOMAINS, None)):
                use = slice(None) if name is None else slice(i, None, 4)
                r = row if name is None else row["by_domain"][name]
                doc = diff[use].mean(axis=1)
                self.assertEqual((r["wins"], r["ties"], r["losses"]),
                                 ((doc > 0).sum(), (doc == 0).sum(), (doc < 0).sum()))
                self.assertEqual((r["fixed"], r["broken"]),
                                 ((hit[use] > 0).sum(), (hit[use] < 0).sum()))
                if name:
                    self.assertEqual(row["domains"][name], doc.mean())
                for group_id, g in enumerate(GROUPS):
                    part = r["groups"][g]
                    mask = self.m[use] == group_id
                    selected = diff[use][mask]
                    self.assertEqual(part["targets"], mask.sum())
                    self.assertEqual(part["gain"], selected.mean())
                    self.assertEqual(part["contribution"], selected.sum() / diff[use].size)
                    self.assertEqual(part["fixed"], (hit[use][mask] > 0).sum())
                    self.assertEqual(part["broken"], (hit[use][mask] < 0).sum())

    def test_five_unrounded_decisions(self):
        rows = [dict(mean=.002, simultaneous=[.001, .003], descriptive=False) for _ in ORDER]
        rows[15].update(mean=.01, simultaneous=[.001, .019])
        rows[6]["mean"] = .0015
        rows[6]["simultaneous"][1] = .00199
        self.assertTrue(all(_checks(rows).values()))
        for number, key in [(7, "scalar_cost"), (13, "opportunity"), (14, "organization"),
                            (15, "organization"), (16, "improves"), (17, "retains")]:
            invalid = deepcopy(rows)
            row = invalid[number - 1]
            row["descriptive"] = True
            self.assertFalse(_checks(invalid)[key])
            row["descriptive"] = False
            if number in (7, 17):
                row["simultaneous"][1] = .002 if number == 7 else .02
            else:
                row["mean"] -= 1e-10
                self.assertFalse(_checks(invalid)[key])
                row["mean"] += 1e-10
                row["simultaneous"][0] = 0.
            self.assertFalse(_checks(invalid)[key])

    def test_constant_by_domain_and_empty_buckets(self):
        same = {key: np.zeros_like(a) for key, a in self.x.items()}
        same["RL"] += (1 + np.arange(64)[:, None] % 4) / 16
        data = summarize(same, self.h, np.zeros_like(self.m))
        self.assertIsNone(data["critical"])
        self.assertFalse(any(data["checks"].values()))
        self.assertTrue(all(r["descriptive"] for r in data["effects"]))
        self.assertIsNone(data["effects"][15]["groups"]["far"]["gain"])
        self.assertIn("unseen (0)", render(data))

    def test_reject_incomplete_misaligned_or_bad_arrays(self):
        x, h, m = self.x, self.h, self.m
        for invalid in (x["D"].T, x["D"].astype(np.float32), np.full(m.shape, np.inf),
                        np.full(m.shape, -1.), np.ma.masked_array(x["D"], mask=False)):
            with self.assertRaises(ValueError):
                summarize({**x, "D": invalid}, h, m)
        for invalid in (m.astype(np.int8), np.full_like(m, 4), m[:20]):
            with self.assertRaises(ValueError):
                summarize(x, h, invalid)
        with self.assertRaises(ValueError):
            summarize(x, {**h, "RA": h["RA"].astype(np.uint8)}, m)
        with self.assertRaises(ValueError):
            summarize({k: x[k] for k in NAMES[1:]}, h, m)

    def test_public_report(self):
        s = self.s
        text = render(s)
        self.assertEqual(text, render(json.loads(json.dumps(s, sort_keys=True, allow_nan=False))))
        for label in ("| 17 | ClusterAll − RA", "| 20 | Q − Cluster",
                      "Both means ≥ 0.002", "8-bit write surprise loss tolerance",
                      "384 centers", "Upper < 0.020", "20,000"):
            self.assertIn(label, text)
        for path, replacement in [(("checks", "organization"), False),
                                  (("effects", 16, "simultaneous"), [0., .02]),
                                  (("effects", 4, "by_domain", "QA", "wins"), 17),
                                  (("effects", 0, "groups", "far", "targets"), 12)]:
            edited = deepcopy(s)
            obj = edited
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate(edited)
