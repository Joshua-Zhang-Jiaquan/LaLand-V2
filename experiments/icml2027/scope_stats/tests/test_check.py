"""Generated arrays only. Check interval, comparator and boundary tampering."""

from copy import deepcopy
import json
import unittest

import numpy as np

from scope_stats import summarize
from scope_stats.check import verify


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(13)
        x = rng.uniform(0.3, 4.0, size=(36, 2, 2, 4, 8, 32))
        s = rng.uniform(1, 3, size=(36, 2, 8, 32))
        m = rng.random((36, 2, 2, 8)) > 0.3
        x[:, :, :, 1][~m] = x[:, :, :, 0][~m]
        x[:, :, :, 2:] = x[:, :, :, 2:].astype(np.float32)
        cls.args = x, s, m
        cls.summary = summarize(x, s, m)

    def test_direct_recalculation(self):
        replay = verify(*self.args, json.loads(json.dumps(self.summary)))
        self.assertEqual(replay["verified_estimates"], 18)
        self.assertLess(replay["max_abs_error"], 1e-12)
        self.assertEqual(replay["criteria"], self.summary["current"]["criteria"])

    def test_perturbed_statistics(self):
        for stage, key, field in (
            ("all", "original_global_gain", "mean"),
            ("first", "original_restricted_gain", "ci95"),
            ("later", "original_short_gain", "by_domain"),
            ("all", "mixed_identity", "ci95"),
            ("first", "original_complete_fp32", "by_domain"),
            ("later", "original_complete_fp32_gain", "mean"),
        ):
            altered = deepcopy(self.summary)
            cell = altered["current"]["effects"][stage][key]
            if field == "mean":
                cell[field] += 0.01
            elif field == "ci95":
                cell[field][1] += 0.01
            else:
                cell[field]["en"] += 0.01
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "paired estimate"):
                verify(*self.args, altered)

    def test_exact_zero_threshold(self):
        x = np.full((36, 2, 2, 4, 8, 32), 2.0)
        s = np.full((36, 2, 8, 32), 2.0)
        m = np.zeros((36, 2, 2, 8), dtype=bool)
        out = summarize(x, s, m)
        self.assertFalse(any(verify(x, s, m, out)["criteria"].values()))
        out["current"]["effects"]["all"]["original_global_gain"]["ci95"][0] = 1e-16
        out["current"]["criteria"]["original_global_gain"] = True
        with self.assertRaisesRegex(ValueError, "lower-bound sign"):
            verify(x, s, m, out)

    def test_probability_edges(self):
        x = np.full((36, 2, 2, 4, 8, 32), 10000.0)
        x[:, 0, 0, 0] = 0.0
        x[:, :, 1, 0] = 1e-22
        x[:, :, 1, 1] = 3e-22
        s = np.full((36, 2, 8, 32), 10000.0)
        m = np.ones((36, 2, 2, 8), dtype=bool)
        self.assertLess(verify(x, s, m, summarize(x, s, m))["max_abs_error"], 2e-11)

    def test_wrong_inputs_and_bits(self):
        x, s, m = self.args
        q = x.copy()
        q[:, :, 0, 2] = q[:, :, 0, 0]
        with self.assertRaisesRegex(ValueError, "paired estimate"):
            verify(q, s, m, self.summary)
        with self.assertRaisesRegex(ValueError, "unchanged"):
            verify(x, s, ~m, self.summary)
        altered = deepcopy(self.summary)
        criteria = altered["current"]["criteria"]
        criteria["mixing"] = not criteria["mixing"]
        with self.assertRaisesRegex(ValueError, "decision drift"):
            verify(*self.args, altered)
        with self.assertRaises(ValueError):
            verify(*self.args, {})
