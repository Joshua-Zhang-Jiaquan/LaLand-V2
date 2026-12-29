"""Catch missing scenarios and mismatched backends before reporting CPU timings."""

import unittest
from positive_tile import review


class Evidence(unittest.TestCase):
    def test_summary(self):
        out = review.summary()
        for k in ("batch_over_online", "factor_over_online"):
            self.assertEqual(out[k]["all"]["cases"], 24)
            self.assertEqual(out[k]["all"]["faster_both"], 24)
        self.assertEqual(out["factor_over_batch"]["all"]["faster_both"], 11)

    def test_different_conditions(self):
        x = review.read("timing-a.json")
        x["hardware_qualified"] = True
        with self.assertRaisesRegex(ValueError, "conditions"):
            review.records(x)

    def test_changed_ratio(self):
        x = review.read("timing-b.json")
        x["cases"][0]["batch_over_online"] = 0
        with self.assertRaisesRegex(ValueError, "ratio"):
            review.records(x)

    def test_repeated_case(self):
        x = review.read("timing-b.json")
        x["cases"][1] = x["cases"][0]
        with self.assertRaisesRegex(ValueError, "membership"):
            review.records(x)

    def test_inconsistent_replay(self):
        x = review.read("timing-b.json")
        x["cases"][2]["checks"]["batch"]["live_saved_views"] += 1
        with self.assertRaisesRegex(ValueError, "unstable"):
            review.paired(review.read("timing-a.json"), x)

    def test_bound(self):
        x = review.read("numerical.json")
        x["cases"][-1]["factor"]["mixed_max_abs"] = 1e-6
        with self.assertRaisesRegex(ValueError, "tolerance"):
            review.numerical(x)

    def test_wrong_stress_seed(self):
        x = review.read("numerical.json")
        x["cases"][0]["seeds"][0] += 1
        with self.assertRaisesRegex(ValueError, "membership"):
            review.numerical(x)
