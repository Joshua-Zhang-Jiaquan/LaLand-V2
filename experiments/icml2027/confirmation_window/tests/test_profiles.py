import unittest
from confirmation_window import profiles


class ConstantSpeedTest(unittest.TestCase):
    def test_final_stage(self):
        self.assertEqual(profiles.PARENT, 8926258176)
        d = profiles.times(400000)
        self.assertEqual(len(d["decisions"]), 129)
        self.assertEqual(d["records"], d["decisions"][1:])
        self.assertAlmostEqual(d["decisions"][-1], 1e10 / 400000 / 450)

    def test_cutoff(self):
        report = profiles.stress()
        self.assertTrue(
            report["projection_only"] and report["repeated_input_seeds"] and report["zero_overhead"]
        )
        self.assertEqual(len(report["pairs"]), 4)
        for label, row in report["pairs"].items():
            self.assertEqual(
                row["common_524k_decision_time_exists"],
                row["speed_ratio"] < report["speed_ratio_must_be_less_than"],
            )
            self.assertEqual(row["passes_scenario"], label == "s28-s27")
            left, right = label.split("-")
            floor = sum(3 * 10**10 * 8 / 3600 / report["throughput"][k] for k in (left, right))
            self.assertAlmostEqual(row["illustrative_six_run_hours"], floor)
        self.assertAlmostEqual(report["pairs"]["s30-s27"]["lower_exclusive"], 55.50294715788, 8)
        self.assertAlmostEqual(report["pairs"]["s30-s27"]["upper_inclusive"], 53.17761606803, 8)
