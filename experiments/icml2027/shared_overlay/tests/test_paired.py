"""Synthetic tests. No model, text panel or private receipts are loaded."""

import json
from math import log
import unittest

import numpy as np

from shared_overlay.paired import summarize


def example():
    meta = [
        dict(domain=d, nbytes=n, source="private-test-marker")
        for d, total in zip(
            ("english", "chinese", "math", "qa"), (4479, 3867, 3721, 3245), strict=True
        )
        for n in (413, 602, 915, total - 1930)
    ]
    # Give each column identical variation across tokens and documents.
    noise = np.arange(16)[:, None] / 32 + np.arange(256)[None, :] / 512
    terms = {
        m: dict(base=p + noise, fixed=q + noise, static=s + noise, posterior=r + noise)
        for m, p, q, s, r in (
            ("F2", 4, 3, 3.5, 2),
            ("F2_off", 5, 4, 4.5, 3),
            ("Qwen", 2, 1.5, 1.75, 1.25),
        )
    }
    return meta, terms


def reference(meta, nats):
    """Recompute each domain separately, including the changing denominators."""
    sizes = np.array([m["nbytes"] for m in meta])
    draws = np.random.default_rng(42).integers(4, size=(10000, 4, 4))
    groups = np.arange(16).reshape(4, 4)

    def bpb(ii):
        return nats[ii].sum(axis=-1) / (sizes[ii].sum(axis=-1) * log(2))

    by_domain = [bpb(g) for g in groups]
    samples = sum(bpb(g[draws[:, j]]) for j, g in enumerate(groups)) / 4
    omissions = [sum(bpb(g[g != i]) for g in groups) / 4 for i in range(16)]
    return by_domain, np.percentile(samples, [2.5, 97.5]), omissions


class TestPaired(unittest.TestCase):
    def test_endpoint_inventory_and_primary(self):
        meta, terms = example()
        result = summarize(meta, terms)
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn("private-test-marker", encoded)
        self.assertEqual(result["target_bytes"], 15312)
        self.assertEqual(result["primary"], "narrowing.posterior")
        self.assertTrue(result["evidence_of_narrowing"])
        self.assertGreater(result["gaps"]["posterior"]["ci95"][0], 0)
        self.assertIn("F2 gain minus Qwen gain", result["signs"]["narrowing"])
        scale = sum(4 * 256 / (n * log(2)) for n in (4479, 3867, 3721, 3245)) / 4
        for rule, gain in (("fixed", 0.5), ("static", 0.25), ("posterior", 1.25)):
            effect = result["narrowing"][rule]
            self.assertAlmostEqual(effect["mean"], gain * scale)
            self.assertEqual(effect["positive"], 16)
            self.assertAlmostEqual(
                effect["mean"],
                result["gaps"]["base"]["mean"] - result["gaps"][rule]["mean"],
            )
            self.assertAlmostEqual(
                effect["mean"],
                result["gains"]["F2"][rule]["mean"]
                - result["gains"]["Qwen"][rule]["mean"],
            )
        self.assertAlmostEqual(result["pointer_gain"]["posterior"]["mean"], scale)
        change = result["fixed_to_posterior"]
        self.assertAlmostEqual(change["F2"]["mean"], scale)
        self.assertAlmostEqual(change["F2_off"]["mean"], scale)
        self.assertAlmostEqual(change["Qwen"]["mean"], 0.25 * scale)
        self.assertAlmostEqual(change["narrowing"]["mean"], 0.75 * scale)
        for m, methods in terms.items():
            for rule, losses in methods.items():
                domain, ci, _ = reference(meta, losses.sum(1))
                endpoint = result["scores"][m][rule]
                self.assertAlmostEqual(endpoint["mean"], sum(domain) / 4)
                np.testing.assert_allclose(endpoint["ci95"], ci, rtol=0, atol=1e-12)

    def test_paired_resampling_and_influence(self):
        meta, terms = example()
        adjustment = np.array([0, 1, 0, -1, 2, 0, -1, 0, 0, 1, 1, 0, 0, -2, -1, 7])
        terms["F2"]["posterior"] += 1.25 - adjustment[:, None]
        terms["F2"]["base"] += 8
        terms["F2"]["posterior"] += 8
        result = summarize(meta, terms)
        primary = result["narrowing"]["posterior"]
        by_domain, ci, omitted = reference(meta, adjustment * 256)
        self.assertAlmostEqual(primary["mean"], sum(by_domain) / 4)
        np.testing.assert_allclose(
            list(primary["by_domain"].values()), by_domain, atol=1e-12
        )
        np.testing.assert_allclose(primary["ci95"], ci, rtol=0, atol=1e-12)
        self.assertFalse(result["evidence_of_narrowing"])
        for key, count in (("positive", 5), ("negative", 4), ("ties", 7)):
            self.assertEqual(primary[key], count)
        loo = primary["leave_one_out"]
        self.assertAlmostEqual(loo["min"], min(omitted))
        self.assertAlmostEqual(loo["max"], max(omitted))
        self.assertEqual(loo["negative"], sum(x < 0 for x in omitted))
        self.assertEqual(loo["positive"], sum(x > 0 for x in omitted))

    def test_exact_no_change_and_order(self):
        meta, terms = example()
        for t in terms.values():
            t.update(fixed=t["base"], static=t["base"], posterior=t["base"])
        result = summarize(meta, terms)
        primary = result["narrowing"]["posterior"]
        self.assertEqual(primary["ci95"], [0.0, 0.0])
        self.assertEqual(primary["ties"], 16)
        self.assertEqual(primary["leave_one_out"]["ties"], 16)
        self.assertFalse(result["evidence_of_narrowing"])
        reverse = {m: dict(reversed(t.items())) for m, t in reversed(terms.items())}
        self.assertEqual(result, summarize(meta, reverse))

    def test_bad_metadata_or_inventory(self):
        meta, terms = example()
        with self.assertRaises(ValueError):
            summarize(meta[:-1], terms)
        for change in (
            {"domain": "other"},
            {"domain": "chinese"},
            {"nbytes": 414},
            {"nbytes": True},
            {"nbytes": 413.0},
            {"nbytes": 0},
        ):
            with self.assertRaises(ValueError):
                summarize([dict(meta[0], **change), *meta[1:]], terms)
        for invalid in (
            dict(terms, F1=terms["F2"]),
            {k: v for k, v in terms.items() if k != "F2_off"},
            dict(terms, Qwen=dict(terms["Qwen"], other=terms["Qwen"]["fixed"])),
            dict(terms, F2={k: v for k, v in terms["F2"].items() if k != "fixed"}),
        ):
            with self.assertRaises(ValueError):
                summarize(meta, invalid)

    def test_bad_losses(self):
        meta, terms = example()
        x = terms["F2_off"]["static"]
        for invalid in (
            x.tolist(),
            x.astype("f4"),
            x[:, :-1],
            x[:-1],
            x.T,
            np.zeros_like(x),
        ):
            terms["F2_off"]["static"] = invalid
            with self.assertRaises(ValueError):
                summarize(meta, terms)
        terms["F2_off"]["static"] = x
        for invalid in (np.nan, np.inf, -1, np.finfo(np.float64).max):
            x[-1, -2:] = invalid
            with self.assertRaises(ValueError):
                summarize(meta, terms)


if __name__ == "__main__":
    unittest.main()
