"""Synthetic recipients only. No checkpoint, neural model or posting trace."""

import json
from math import log
from unittest import TestCase

import numpy as np

from mass_floor import stats


def panel(n):
    keys = ["buffer", "full", "uncapped", "cap", "half", "proposal"]
    if n == 36:
        keys.append("filtered")
    return {k: np.full((n, 2, 3, 256), 3.0, np.float64) for k in keys}


def draws(n):
    rng = np.random.Generator(np.random.PCG64(42))
    a = 10 if n == 20 else 3
    return np.column_stack(
        (rng.integers(a, size=(10000, a)), a + rng.integers(n - a, size=(10000, n - a)))
    )


class Inference(TestCase):
    def test_null_retained_and_no_secondary_decision(self):
        x = panel(20)
        out = stats.summarize(x, primary=True)
        self.assertEqual((out["pairs"], out["recipients"], out["targets"]), (20, 40, 10240))
        self.assertEqual(
            out["criteria"], dict(positive_lower_band=[], all_five=False, useful_beyond_131k=False)
        )
        self.assertEqual(out["radius"], 0.0)
        for k in stats.PRIMARY:
            self.assertEqual(out["contrasts"][k]["band95"], [0.0, 0.0])
            self.assertEqual(out["contrasts"][k]["ties"], 20)
        del out["criteria"]
        self.assertEqual(stats.summarize(x, primary=False), out)

    def test_distinct_joint_and_distance_findings(self):
        x = panel(20)
        x["full"] -= 1
        x["proposal"][:, :, 0] -= 0.5
        x["proposal"][:, :, 1] -= 0.125
        x["proposal"][:, :, 2] -= 0.25
        x["uncapped"] -= 0.75
        x["half"] -= 0.25
        x["cap"] -= 0.5
        out = stats.summarize(x, primary=True)
        self.assertTrue(out["criteria"]["useful_beyond_131k"])
        self.assertFalse(out["criteria"]["all_five"])
        self.assertEqual(
            out["criteria"]["positive_lower_band"], ["buffer", "half", "truncated", "exchanged"]
        )
        self.assertEqual(out["contrasts"]["full"]["mean"], -0.5)
        self.assertEqual(out["contrasts"]["uncapped"]["mean"], -0.25)
        x["cap"] += 0.125
        self.assertTrue(stats.summarize(x, primary=True)["criteria"]["all_five"])
        x["proposal"][:, :, 2] = x["proposal"][:, :, 0]
        self.assertFalse(stats.summarize(x, primary=True)["criteria"]["useful_beyond_131k"])

    def test_independent_stratified_resampling(self):
        for n, groups, split in ((20, ("english", "chinese"), 10), (36, ("en", "math"), 3)):
            rng = np.random.default_rng(77)
            x = panel(n)
            for k in x:
                if k != "buffer":
                    x[k] -= rng.uniform(
                        0, 1 if k in ("uncapped", "full") else 0.05, size=(n, 2, 3, 1)
                    )
                if n == 36:
                    x[k][:, :, 1] = x["buffer"][:, :, 1]
                x[k].setflags(write=False)
            s = stats.summarize(x, primary=n == 20)
            json.dumps(s, allow_nan=False)
            idx = draws(n)
            controls = {k: a[:, :, 0] for k, a in x.items() if k != "proposal"}
            controls.update(truncated=x["proposal"][:, :, 1], exchanged=x["proposal"][:, :, 2])
            self.assertEqual(set(controls), set(s["contrasts"]))
            errors = []
            for k, v in controls.items():
                pair = (v - x["proposal"][:, :, 0]).mean(-1).mean(-1)
                boot = pair[idx].mean(axis=1)
                row = s["contrasts"][k]
                self.assertAlmostEqual(row["mean"], pair.mean())
                np.testing.assert_allclose(
                    row["ci95"], np.quantile(boot, [0.025, 0.975]), rtol=0, atol=1e-12
                )
                self.assertAlmostEqual(row["by_domain"][groups[0]], pair[:split].mean())
                self.assertAlmostEqual(row["by_domain"][groups[1]], pair[split:].mean())
                self.assertEqual(row["positive"], int((pair > 1e-12).sum()))
                self.assertEqual(row["negative"], int((pair < -1e-12).sum()))
                if n == 20 and k in ("buffer", "half", "cap", "truncated", "exchanged"):
                    errors.append(abs(boot - pair.mean()))
                else:
                    self.assertNotIn("band95", row)
            if n == 20:
                radius = np.quantile(np.max(errors, axis=0), 0.95)
                self.assertAlmostEqual(s["radius"], radius)
                for k in stats.PRIMARY:
                    z = s["contrasts"][k]
                    np.testing.assert_allclose(
                        z["band95"], [z["mean"] - radius, z["mean"] + radius], atol=1e-12
                    )
            else:
                self.assertNotIn("radius", s)
                self.assertNotIn("criteria", s)
                self.assertEqual(s["targets"], 18432)
                self.assertEqual(s["contrasts"]["truncated"], s["contrasts"]["buffer"])
                self.assertEqual(s["risk"]["filtered"]["truncated"]["max_interval"], 0.0)

    def test_ties_are_whole_pair_ties(self):
        x = panel(20)
        x["full"][:4, :, 0] -= np.array(
            [[0.25, -0.25], [0.5e-12, 0.5e-12], [2e-12, 2e-12], [-2e-12, -2e-12]]
        )[:, :, None]
        row = stats.summarize(x, primary=False)["contrasts"]["full"]
        self.assertEqual((row["positive"], row["negative"], row["ties"]), (1, 1, 18))


class Diagnostics(TestCase):
    def test_worst_empty_and_interior_span(self):
        rng = np.random.default_rng(42)
        offsets = rng.normal(size=(3, 256))
        offsets[0] = -1
        expected = [max(0.0, *(np.cumsum(row[k:]).max() for k in range(256))) for row in offsets]
        np.testing.assert_allclose(stats._worst(offsets), expected, rtol=0, atol=1e-12)
        offsets[:] = 0
        offsets[0, :2] = [-1e25, 0.25]
        self.assertEqual(stats._worst(offsets)[0], 0.25)

    def test_prefix_and_interval_risk_are_different(self):
        x = panel(20)
        for key in ("uncapped", "full"):
            x[key][0, 0, 2, :5] += [-1, 0.125, 0.25, -1.0, 0.25]
        out = stats.summarize(x, primary=True)
        for k in ("uncapped", "full"):
            r = out["risk"][k]["exchanged"]
            self.assertEqual(r["intervals_above_cap"], 1)
            self.assertEqual(r["max_interval"], 0.375)
            self.assertAlmostEqual(r["worst"]["mean"], 0.375 / 40)
            self.assertAlmostEqual(r["worst"]["by_domain"]["english"], 0.375 / 20)
            self.assertEqual(r["worst"]["ties"], 19)
            self.assertEqual(out["risk"][k]["intact"]["max_interval"], 0)
        x["uncapped"][0, 0, 2, 0] = 3
        with self.assertRaisesRegex(ValueError, "prefix"):
            stats.summarize(x, primary=False)

    def test_each_interval_bound(self):
        cap = log(2) / 4
        for i, key in enumerate(("cap", "half", "proposal", "filtered")):
            x = panel(36 if key == "filtered" else 20)
            z = x[key][-1, 1, i % 3]
            z[:3] += [-2, 0.1, cap - 0.1 + 0.5e-9]
            r = stats.summarize(x, primary=False)["risk"][key][stats.VIEWS[i % 3]]
            self.assertEqual(r["intervals_above_cap"], 0)
            z[2] += 1e-9
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "contiguous"):
                stats.summarize(x, primary=False)

    def test_panel_identities(self):
        for key in ("full", "filtered", "proposal", "cap", "half", "uncapped"):
            x = panel(36)
            x[key][-1, 0, 1, 100] -= 0.001
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "truncated"):
                stats.summarize(x, primary=False)
        for i in range(3):
            x = panel(20)
            x["buffer"][1, 0, i, 0] += 1e-13
            with self.assertRaisesRegex(ValueError, "buffer"):
                stats.summarize(x, primary=True)

    def test_bad_inputs(self):
        x = panel(20)
        z = x["full"]
        for bad in (
            z[:-1],
            z[:, :, :, :255],
            z.astype(np.float32),
            np.ma.array(z),
            z * np.nan,
            z * np.inf,
            -z,
        ):
            with self.assertRaises(ValueError):
                stats.summarize(dict(x, full=bad), primary=True)
        for data, flag in (
            (x, 1),
            (panel(36), True),
            (dict(x, filtered=z), False),
            (panel(21), False),
            (dict(x, buffer=None), True),
            ({}, True),
        ):
            with self.assertRaises(ValueError):
                stats.summarize(data, primary=flag)
