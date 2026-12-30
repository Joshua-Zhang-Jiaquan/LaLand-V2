"""Check byte pins and independently exercise semantic controls on public aggregates."""

import json
import unittest

from direct_results import answers


class AnswerChecks(unittest.TestCase):
    def setUp(self):
        self.direct = json.loads(answers.DIRECT.read_bytes())
        self.parent = json.loads(answers.JOINT.read_bytes())
        self.data = self.direct["results"]

    def reject_mutation(self):
        with self.assertRaises(ValueError):
            answers._check(self.direct, self.parent)

    def test_published_counts_and_limits(self):
        result = answers.review()
        self.assertTrue(result["generation_component_passed"])
        self.assertFalse(result["eligible_for_nomination"])
        self.assertFalse(result["ordinary_text_checked"])
        self.assertEqual(result["keys"]["original"], [4, 4, 40, 39])
        self.assertEqual(result["keys"]["source_shift"], [0, 0, 40, 38])
        self.assertEqual(result["keys"]["removed"], [0, 0, 0, 0])
        self.assertEqual(result["net_by_language"]["english"], [1, 1, 20, 20])
        self.assertEqual(result["net_by_language"]["chinese"], [3, 3, 20, 19])
        self.assertEqual(result["net_gain"], {"estimate": 0.875, "ci95": [0.775, 0.975]})
        self.assertEqual(result["linked_exact"], [235, 301, 303, 301])
        self.assertEqual(result["linked_answer_tokens"], 1999)
        self.assertAlmostEqual(result["linked_causal_nll"][3], 1.9106661591412366)
        self.assertEqual(result["singleton_vs_joint"]["linked"], dict(wins=0, losses=0, ties=512))
        self.assertEqual(result["singleton_vs_joint"]["original"]["wins"], 35)
        self.assertEqual(result["singleton_vs_joint"]["source_shift"]["wins"], 38)

    def test_whitespace_changes_either_digest(self):
        d, j = answers.DIRECT.read_bytes(), answers.JOINT.read_bytes()
        for first, second in ((d + b" ", j), (d, j + b"\n")):
            with self.assertRaisesRegex(ValueError, "digest"):
                answers.verify(first, second)

    def test_reject_training_eligibility(self):
        self.direct["source"]["eligible_for_nomination"] = True
        self.reject_mutation()

    def test_reject_mismatched_route_parent(self):
        self.parent["source"]["paired_sha256"] = "0" * 64
        self.reject_mutation()

    def test_counts_must_be_integers(self):
        self.data["strata"]["linked"]["english"]["math"]["counts"]["total"][3] = False
        self.reject_mutation()

    def test_unchanged_rate_cannot_hide_gains_and_losses(self):
        record = self.data["linked"]["overall"]["counts"]["changes"][answers.PRIMARY]
        record.update(wins=1, losses=1, ties=510)
        self.reject_mutation()

    def test_bucket_probe_count(self):
        self.data["single"]["original"]["counts"]["actions"]["singleton_bucket_reads"] = 0
        self.reject_mutation()

    def test_language_net(self):
        self.data["single"]["net_by_language"]["chinese"]["counts"]["total"][3] = 20
        self.reject_mutation()

    def test_token_weighting_despite_self_consistent_contrasts(self):
        # Perturb a singleton task loss and every derived contrast together.
        metric = self.data["linked"]["tasks"]["related"]["metrics"]["causal_nll"]
        metric["cells"]["singleton"]["estimate"] += 0.00001
        for key, row in metric["contrasts"].items():
            if key.startswith("singleton_minus_"):
                row["estimate"] += 0.00001
        self.reject_mutation()

    def test_bad_endpoint_passes_order_and_grid_but_fails_exact_convolution(self):
        primary = self.data["single"]["net"]["metrics"]["net_exact"]["contrasts"][answers.PRIMARY]
        primary["ci95"][0] = self.data["independent_net"]["ci95"][0] = 0.75
        self.reject_mutation()

    def test_unphysical_interval(self):
        self.data["linked"]["overall"]["metrics"]["first"]["cells"]["local"]["ci95"][0] = float(
            "nan"
        )
        self.reject_mutation()

    def test_generation_decision(self):
        self.data["generation_component_passed"] = False
        self.reject_mutation()
