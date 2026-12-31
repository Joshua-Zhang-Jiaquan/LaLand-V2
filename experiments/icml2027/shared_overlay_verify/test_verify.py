"""Generated observations only. The original paired reporter is exercised as a black box."""

from copy import deepcopy
from math import log
import unittest

import numpy as np
from shared_overlay.paired import summarize
from shared_overlay.run import paths
from shared_overlay_verify import verify


def example():
    # Interleave the four groups and deliberately vary document sizes.
    domains = {"english": 4479, "chinese": 3867, "math": 3721, "qa": 3245}
    meta = [
        dict(domain=d, nbytes=(410, 560, 925, total - 1895)[i], unused="omitted")
        for i in range(4)
        for d, total in domains.items()
    ]
    noise = np.arange(16)[:, None] / 32 + np.arange(256)[None, :] / 512
    terms = {
        key: dict(base=p + noise, fixed=q + noise, static=s + noise, posterior=r + noise)
        for key, p, q, s, r in (
            ("F2", 5, 4, 4.5, 3.25),
            ("F2_off", 6, 5, 5.5, 4.25),
            ("Qwen", 2, 1.75, 1.875, 1.5),
        )
    }
    return meta, terms


class IndependentTest(unittest.TestCase):
    def test_improved_gap_does_not_mean_lower_loss(self):
        meta, terms = example()
        summary = summarize(meta, terms)
        self.assertIs(verify(meta, terms, summary), True)
        scale = sum(256 / (log(2) * b) for b in (4479, 3867, 3721, 3245))
        self.assertAlmostEqual(summary["narrowing"]["posterior"]["mean"], 1.25 * scale)
        self.assertAlmostEqual(summary["gaps"]["posterior"]["mean"], 1.75 * scale)
        self.assertNotAlmostEqual(scale, 4096 / (15312 * log(2)))
        self.assertAlmostEqual(summary["pointer_gain"]["fixed"]["mean"], scale)

    def test_exact_zero_and_decision_boundary(self):
        meta, terms = example()
        for methods in terms.values():
            for k in methods:
                methods[k] = methods["base"]
        summary = summarize(meta, terms)
        self.assertIs(verify(meta, terms, summary), False)
        self.assertEqual(summary["narrowing"]["posterior"]["ties"], 16)
        summary["narrowing"]["posterior"]["ci95"] = [1e-16, 2e-16]
        with self.assertRaises(ValueError):
            verify(meta, terms, summary)

    def test_generated_overlay_with_abstentions_and_near_ties(self):
        meta, _ = example()
        rng = np.random.default_rng(12)
        ids = rng.integers(0, 50, (16, 4096))
        ids[::3, -64:] = ids[::3, 90:154]
        base = {k: rng.exponential(3, (16, 256)) for k in ("F2", "F2_off", "Qwen")}
        terms, audit = paths(ids, base)
        self.assertGreater(audit["coverage"]["inactive"], 0)
        self.assertGreater(audit["coverage"]["correct"], 0)
        summary = summarize(meta, terms)
        self.assertIs(verify(meta, terms, summary), summary["evidence_of_narrowing"])

    def test_rejects_wrong_weights_statistics_and_decisions(self):
        meta, terms = example()
        summary = summarize(meta, terms)
        for location, replacement in [
            ("method", "global"),
            ("units", "nats per token"),
            ("target_bytes", 4096),
            ("primary", "gaps.posterior"),
            ("evidence_of_narrowing", False),
            ("signs.pointer_gain", "reverse"),
            ("gaps.fixed.mean", -1.0),
            ("gains.F2.posterior.by_domain.qa", 0.0),
            ("narrowing.posterior.ci95", [0.0, 0.0]),
            ("scores.Qwen.base.leave_one_out.min", 0.0),
            ("gains.F2_off.static.positive", 0),
            ("fixed_to_posterior.narrowing.leave_one_out.ties", True),
            ("pointer_gain.base.mean", float("nan")),
        ]:
            with self.subTest(location=location):
                broken = deepcopy(summary)
                node = broken
                *keys, field = location.split(".")
                for k in keys:
                    node = node[k]
                node[field] = replacement
                with self.assertRaises(ValueError):
                    verify(meta, terms, broken)

    def test_invalid_metadata_and_numerical_inputs(self):
        meta, terms = example()
        for bad in (
            None,
            meta[:-1],
            [dict(meta[0], nbytes=True), *meta[1:]],
            [dict(meta[0], nbytes=411), *meta[1:]],
        ):
            with self.assertRaisesRegex(ValueError, "metadata|documents|coverage"):
                verify(bad, terms, {})
        for bad in (
            np.zeros((16, 255)),
            np.ones((16, 256), np.float32),
            np.full((16, 256), -1.0),
            np.full((16, 256), np.inf),
            np.full((16, 256), np.finfo(float).max),
        ):
            terms["F2"]["posterior"] = bad
            with self.assertRaisesRegex(ValueError, "loss|nonfinite"):
                verify(meta, terms, {})
