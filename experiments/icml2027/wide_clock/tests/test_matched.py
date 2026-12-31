import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from wide_clock import GRID, bracket, estimate, run
from window_gain import ARMS, STRATA


class Matched(unittest.TestCase):
    def test_clocks_only(self):
        t = dict(zip(GRID, (10, 12, 15, 16)))
        self.assertEqual(bracket(t, 12), (11136, 11136, 0))
        self.assertEqual(bracket(t, 14), (11136, 11264, 2 / 3))
        self.assertEqual(bracket(t, 10), (11008, 11008, 0))
        self.assertEqual(bracket(t, 16), (11392, 11392, 0))
        for bad in (
            {},
            {11136: 3},
            {11008: 3, 11264: 5},
            {11002: 2, 11008: 3},
            {11008: 3, 11136: 3},
            {11008: 3, 11136: float("nan")},
            {11008: True},
        ):
            with self.assertRaises(ValueError):
                bracket(bad, 4)
        values = np.ones((256, 4))
        for point, last, reason in (
            (1, 4, "before_first"),
            (17, 4, "stage_exhausted"),
            (17, 3, "pending"),
        ):
            r = estimate(dict(list(t.items())[:last]), point, 11264, {11264: values}, values)
            self.assertFalse(r["bracketed"])
            self.assertEqual(set(r["effects"]), {"same"})
            self.assertEqual(r["reason"], reason)
        with self.assertRaises(ValueError):
            estimate(t, 13, 11392, {11392: values}, values)

    def test_independent_sampling(self):
        x = np.arange(1, 257) / 256
        corrected = np.full((256, 4), 4.0)
        before = corrected + np.column_stack((x / 2, x, x, 2 * x))
        after = corrected - np.column_stack((x / 4, x / 2, x / 2, x))
        obs = {11136: before, 11264: after}
        r = estimate({11008: 3, 11136: 4, 11264: 8}, 5, 11136, obs, corrected)
        self.assertEqual(r["later_weight"], 0.25)
        self.assertTrue(r["positive_estimate"])
        self.assertFalse(r["positive_both_observed"])
        interp = r["effects"]["interpolated"]
        self.assertAlmostEqual(interp["context"]["mean"], x.mean() * 5 / 16)
        self.assertAlmostEqual(interp["first_long"]["mean"], x.mean() * 5 / 4)
        self.assertAlmostEqual(interp["long"]["mean"], x.mean() * 5 / 8)
        rng = np.random.default_rng(42)
        draws = (
            sum(
                block[rng.integers(64, size=(10000, 64))].mean(1)
                for block in (x * 5 / 8).reshape(4, 64)
            )
            / 4
        )
        np.testing.assert_allclose(
            interp["long"]["ci95"], np.percentile(draws, [2.5, 97.5]), atol=2e-12, rtol=0
        )
        self.assertEqual(interp["long"]["by_domain"]["math"], x[128:192].mean() * 5 / 8)

    def test_full_cohort_required(self):
        with TemporaryDirectory() as temp, patch.object(run.ordinary, "HERE", Path(temp)):
            path = Path(temp)
            (path / "evidence").mkdir()
            (path / "pins.json").write_text(json.dumps({"flat-11008.json": "a" * 64}))
            self.assertEqual(run._available(), {})
            with self.assertRaises(ValueError):
                run.replay(path, 11136, run._available(), {})
            (path / "evidence/all-11136.json").touch()
            (path / "pins.json").write_text(json.dumps({"all-11136.json": "b" * 64}))
            with self.assertRaises(ValueError):
                run._available()

    def test_reject_incomplete_and_changed_aggregate(self):
        partial = dict(version="wide-ordinary-v1", results=dict(arms=["F1", "F2"]))
        with (
            patch.object(run.ordinary, "read", return_value=partial),
            self.assertRaisesRegex(ValueError, "incorrect design"),
        ):
            run._point(Path("."), 11008, "a" * 64, {})
        report = dict(current=dict(observations=[dict(arm=a) for a in ARMS]))
        with (
            patch.object(run.ordinary, "read", return_value=report),
            patch.object(run, "check"),
            patch.object(run.ordinary, "receipt"),
            patch.object(run.ordinary, "combine", return_value=dict(report, changed=True)),
            self.assertRaisesRegex(ValueError, "measurements changed"),
        ):
            run._point(Path("."), 11008, "a" * 64, {})

    def test_two_readers_two_clocks_and_minimum_horizon(self):
        def cell(x):
            return dict(mean=x, ci95=[x, x], by_domain={d: x for d in STRATA})

        refs = {
            zone: {
                g + "2_vs_" + g + "1" + suffix: cell(v)
                for g in "FH"
                for suffix, v in (("", 1), ("_context", 0.5))
            }
            for zone in ("all", "first")
        }

        def point(root, n, pin, bounds):
            current = {}
            for a in ARMS:
                value = 3 if a[1] == "2" else 4
                short = 3 if a[1] == "2" else 3.5
                rows = [
                    dict(short=dict(nll=short, first=short), long=dict(nll=value, first=value))
                ] * 256
                data = dict(rows=rows, hours=n + 1024 - (32 if a[1] == "2" else 0))
                current[a] = (dict(step=n, nll=value, sha256=a + str(n)), None, data)
            return dict(results=dict(effects=refs)), current

        def streams(out, a, bounds):
            for n in GRID:
                two = a[1] == "2"
                h = n + 1024 - (32 if two else 0)
                yield n, dict(hours=h, dev=3 if two else 4, dev_metric="causal"), dict(
                    credited_hours=n + (160 if a == "H2" else 0),
                    trainer_hours=h,
                    prefix_sha256="d" * 64,
                )

        with (
            patch.object(run, "_point", side_effect=point) as called,
            patch.object(run.history, "prefixes", streams),
            patch.object(run.history, "stable"),
        ):
            clocks, results = run.replay(Path("."), 11136, dict.fromkeys(GRID), {})
            self.assertEqual(tuple(clocks), GRID)
            self.assertEqual(called.call_count, 4)
            self.assertEqual(results["F"]["credited_hours"]["later"], 11136)
            self.assertEqual(results["H"]["credited_hours"]["later"], 11392)
            self.assertEqual(results["H"]["trainer_hours"]["earlier"], 11008)
            self.assertTrue(results["F"]["trainer_hours"]["positive_both_observed"])
            refs["first"]["H2_vs_H1"]["mean"] += 0.1
            with self.assertRaisesRegex(ValueError, "equal-position"):
                run.replay(Path("."), 11136, dict.fromkeys(GRID), {})
