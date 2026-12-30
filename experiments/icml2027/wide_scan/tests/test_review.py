"""Each mutation is applied in memory to the verified published aggregates."""

from copy import deepcopy
import unittest

from wide_scan import review


class Review(unittest.TestCase):
    def test_complete_evidence(self):
        outcome = review.verify()
        self.assertEqual(set(outcome["stress"]), {"single", "pairs"})
        self.assertEqual(len(outcome["timing"]), 2)

    def test_reject_misleading_stress_records(self):
        source = review.read("stress.json")
        for edit in (
            lambda x: x["cases"].pop(),
            lambda x: x.update(candidate_final_reads=47),
            lambda x: x.update(hardware_qualified=True),
            lambda x: x["cases"][0]["single"].pop("fp32_pages"),
            lambda x: x["cases"][1]["pairs"]["fp64_pages"]["state_grad_l2"].pop("forget"),
            lambda x: x["cases"][2]["pairs"]["fp32_pages"].update(kv_grad_l2=0.25),
            lambda x: x["extrema"]["single"]["fp64_pages"].update(mass_max_rel=123),
            lambda x: x["cases"][0]["pairs"]["fp64_pages"].update(query_min=-1),
            lambda x: x["cases"][2]["single"]["fp64_pages"].update(nonpositive_features=-1),
        ):
            bad = deepcopy(source)
            edit(bad)
            with self.assertRaises(ValueError):
                review.stress_summary(bad)

    def test_exact_thresholds(self):
        row = dict(
            nonpositive_features=0,
            nonpositive_queries=0,
            query_min=1,
            mass_max_rel=0,
            kv_grad_l2=0,
            mixed_max_abs=0,
        )
        self.assertTrue(review.passed(row))
        for k, x in (
            ("nonpositive_features", 1),
            ("nonpositive_queries", 1),
            ("mass_max_rel", 5e-6),
            ("kv_grad_l2", 5e-6),
            ("mixed_max_abs", 1e-6),
        ):
            self.assertFalse(review.passed({**row, k: x}))
