"""Generated inputs and an independent stratified frequency bootstrap."""

import csv
import io
import json
import unittest
from itertools import combinations

import numpy as np

from matched_screen import render, summarize, trajectory_csv

ARMS = ("plain", "confidence", "follow", "credit")
DOMAINS = ("English", "Chinese", "math", "QA")


def panels():
    rng = np.random.default_rng(17)
    result = {a: {} for a in ARMS}
    for arm in ARMS:
        for step in (0, 16, 64, 256, 512):
            x = np.empty((64, 8))
            x[:, :3] = 3 + rng.random((64, 3)) + (np.arange(64) % 4)[:, None] / 4
            x[:, 3] = rng.random(64)
            x[:, 4:] = rng.integers(0, 257, (64, 4)) / 256
            if step == 256:
                x[:, 2] = .125
            result[arm][step] = x
    return result


def weights():
    rng = np.random.Generator(np.random.PCG64(177313))
    draws = rng.integers(16, size=(20000, 4, 16))
    w = np.empty((20000, 64))
    for j in range(16):
        w[:, 4*j:4*j+4] = np.count_nonzero(draws == j, axis=-1)
    return w / 64


class Screen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = panels()
        cls.s = summarize(cls.panels)

    def test_latest_step_means_and_signs(self):
        s = self.s
        self.assertEqual((s["step"], s["checkpoints"]), (512, 5))
        self.assertEqual(len(s["pairs"]), 6)
        self.assertEqual(len(s["corrections"]), 12)
        self.assertEqual([(r["left"], r["right"]) for r in s["pairs"]], list(combinations(ARMS, 2)))
        for j, a in enumerate(ARMS):
            x, start = self.panels[a][512], self.panels[a][0]
            m = s["arms"][a]
            self.assertGreater(m["final"], 3.)
            self.assertAlmostEqual(m["assigned"], x[:, 3].mean())
            self.assertEqual(m["available"], x[:, 4].mean())
            for i, d in enumerate(DOMAINS):
                self.assertAlmostEqual(s["domains"][d][a]["initial"], x[i::4, 1].mean())
            one, two, drift = s["corrections"][3*j:3*j+3]
            self.assertAlmostEqual(one["loss"]["mean"], x[:, 1].mean() - x[:, 2].mean())
            self.assertAlmostEqual(two["loss"]["mean"], x[:, 0].mean() - x[:, 2].mean())
            self.assertAlmostEqual(drift["loss"]["mean"], x[:, 0].mean() - start[:, 0].mean())
            self.assertAlmostEqual(drift["accuracy_pp"]["mean"], 100*(x[:, 5] - start[:, 5]).mean())

    def test_four_simultaneous_families_and_domain_limits(self):
        w = weights()
        final = {a: self.panels[a][512] for a in ARMS}
        for group in ("corrections", "pairs"):
            for metric in ("loss", "accuracy_pp"):
                k, scale = (0, 1) if metric == "loss" else (5, -100)
                if group == "pairs":
                    vs = [scale * (final[a][:, k+2] - final[b][:, k+2]) for a, b in combinations(ARMS, 2)]
                else:
                    vs = []
                    for a in ARMS:
                        x = final[a]
                        vs.extend([scale * (x[:, k+1] - x[:, k+2]), scale * (x[:, k] - x[:, k+2]),
                                   abs(scale) * (x[:, k] - self.panels[a][0][:, k])])
                docs = np.column_stack(vs)
                boot = w @ docs
                obs = docs.mean(axis=0)
                sd = np.std(boot, axis=0, ddof=1)
                critical = np.percentile(np.max(np.abs(boot - obs) / sd, axis=1), 95)
                fam = self.s["inference"]["families"][group + "_" + metric]
                self.assertEqual(fam["size"], len(vs))
                self.assertAlmostEqual(fam["critical"], critical, places=11)
                limits = np.percentile(boot, [2.5, 97.5], axis=0)
                for j, record in enumerate(self.s[group]):
                    v = record[metric]
                    self.assertAlmostEqual(v["mean"], obs[j])
                    np.testing.assert_allclose(v["pointwise"], limits[:, j], atol=1e-12)
                    interval = obs[j] + np.array([-1, 1]) * critical * sd[j]
                    np.testing.assert_allclose(v["simultaneous"], interval, atol=1e-12)
                    self.assertEqual(v["simultaneous_includes_zero"], interval[0] <= 0 <= interval[1])
                for i, d in enumerate(DOMAINS):
                    local = 4 * w[:, i::4] @ docs[i::4]
                    limits = np.percentile(local, [2.5, 97.5], axis=0)
                    for j, record in enumerate(self.s[group]):
                        v = record[metric]
                        self.assertAlmostEqual(v["domains"][d], docs[i::4, j].mean())
                        np.testing.assert_allclose(v["domain_pointwise"][d], limits[:, j], atol=1e-12)

    def test_fixed_contrasts(self):
        p = panels()
        for arm in p.values():
            for x in arm.values():
                x[:] = [2., 1.5, 1., .4, .5, .25, .25, .5]
        summary = summarize(p)
        self.assertTrue(all(f["critical"] is None for f in summary["inference"]["families"].values()))
        self.assertTrue(summary["pairs"][0]["loss"]["simultaneous_includes_zero"])
        self.assertFalse(summary["corrections"][0]["loss"]["pointwise_includes_zero"])
        self.assertIn("all fixed", render(summary))

    def test_public_json_and_markdown(self):
        def check(value):
            if isinstance(value, dict):
                for v in value.values():
                    check(v)
            if isinstance(value, list):
                self.assertLessEqual(len(value), 100)
                for v in value:
                    check(v)
        summary = json.loads(json.dumps(self.s, allow_nan=False))
        check(summary)
        md = render(summary)
        self.assertEqual(md.count("Native drift |"), 8)
        for a, b in combinations(ARMS, 2):
            self.assertIn(f"| {a} | {b} | NLL |", md)
            self.assertIn(f"| {a} | {b} | Top one (pp) |", md)
        self.assertIn("Exploratory", md)
        self.assertIn("selection", md)

    def test_full_schedule_csv(self):
        steps = [0, 16, 64, *range(256, 38401, 256)]
        s = {a: {k: self.panels[a].get(k, self.panels[a][512]) for k in reversed(steps)} for a in ARMS}
        rows = list(csv.DictReader(io.StringIO(trajectory_csv(s))))
        self.assertEqual([(int(r["step"]), r["arm"]) for r in rows], [(k, a) for k in steps for a in ARMS])
        self.assertAlmostEqual(float(rows[-1]["final"]), self.s["arms"]["credit"]["final"])
        self.assertEqual(float(rows[0]["native_since_start_loss"]), 0)
        self.assertEqual(float(rows[-1]["QA_initial_top"]), self.panels["credit"][512][3::4, 6].mean())

    def test_reject_mismatches_and_nonintegral_counts(self):
        for fn in (summarize, trajectory_csv):
            p = panels()
            del p["plain"][256]
            with self.assertRaises(ValueError):
                fn(p)
            p = panels()
            p["credit"][768] = p["credit"][512]
            with self.assertRaises(ValueError):
                fn(p)
            with self.assertRaises(ValueError):
                fn({"plain": self.panels["plain"]})
            for col, bad in ((0, np.nan), (1, -.01), (3, 1.01), (4, .1), (7, .1)):
                p = panels()
                p["follow"][16][0, col] = bad
                with self.assertRaises(ValueError):
                    fn(p)
            for x in (np.zeros((63, 8)), np.zeros((64, 8), np.float32)):
                p = panels()
                p["follow"][64] = x
                with self.assertRaises(ValueError):
                    fn(p)
