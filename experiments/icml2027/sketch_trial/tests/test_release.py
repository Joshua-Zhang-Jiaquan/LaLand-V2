import json
import unittest

from sketch_trial import check_result as publication


class PublishedResult(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((publication.ROOT / "result.json").read_bytes())

    def test_tables(self):
        publication.release()

    def test_wrong_effect(self):
        self.data["primary"]["effects"][5]["domains"]["math"] += 1.e-6
        with self.assertRaises(ValueError):
            publication.check(self.data)

    def test_error_disguised_as_feedback_gain(self):
        self.data["intervention"]["shapley"]["address"]["mean"] += 1.e-3
        with self.assertRaises(ValueError):
            publication.check(self.data)

    def test_conditional_nll_used_as_pooled_contribution(self):
        group = self.data["intervention"]["diagnostics"][-1]["groups"]["early"]
        group["gain"] = self.data["intervention"]["effects"][11]["mean"]
        with self.assertRaises(ValueError):
            publication.check(self.data)

    def test_interval_issue(self):
        self.data["intervention"]["effects"][0]["simultaneous"][0] = .001
        with self.assertRaises(ValueError):
            publication.check(self.data)

    def test_primary_switch(self):
        self.data["primary"]["checks"]["feedback"] = True
        with self.assertRaises(ValueError):
            publication.check(self.data)
