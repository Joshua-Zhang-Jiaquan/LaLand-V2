"""Independent integer examples for shape-only schedule comparisons."""

import json
import unittest

from selective_replay.frontier import compare


def record(work, peak, forward_peak=40):
    return dict(
        matrix_flops=work,
        forward_matrix_flops=20,
        sampled_peak_bytes=peak,
        forward_peak_bytes=forward_peak,
    )


def sample():
    return {
        "native": record(50, 40),
        "cast": record(100, 90),
        "ce2": record(80, 90),
        "layer1": record(80, 90, 60),
        "local": record(80, 80, 50),
        "head": record(70, 130, 70),
        "body": record(90, 70),
        "both": record(70, 130, 85),
    }


class FrontierTests(unittest.TestCase):
    def test_tradeoffs_ties_and_strict_advantage_in_either_dimension(self):
        result = compare(sample())
        self.assertEqual(result["frontier"], ["local", "head", "body", "both"])
        self.assertEqual(result["ties"], [["ce2", "layer1"], ["head", "both"]])
        rows = result["rows"]
        self.assertEqual(rows["cast"]["dominated_by"], ["ce2", "layer1", "local", "body"])
        self.assertEqual(rows["local"]["dominates"], ["cast", "ce2", "layer1"])
        self.assertEqual(rows["ce2"]["dominates"], ["cast"])
        self.assertEqual(rows["ce2"]["dominated_by"], ["local"])
        self.assertEqual(rows["head"]["dominates"], [])
        self.assertNotIn("native", rows)
        self.assertNotIn("dominates", result["native"])

    def test_signed_differences_include_backward_and_forward_storage(self):
        result = compare(sample())
        self.assertEqual(result["reference"], "cast")
        self.assertEqual(result["forward_matrix_flops"], 20)
        row = result["rows"]["local"]
        self.assertEqual(row["backward_matrix_flops"], 60)
        self.assertEqual(
            row["delta_vs_cast"],
            dict(record(-20, -10, 10), forward_matrix_flops=0, backward_matrix_flops=-20),
        )
        self.assertEqual(
            row["fraction_vs_cast"],
            dict(
                matrix_flops=-0.2,
                forward_matrix_flops=0,
                backward_matrix_flops=-0.25,
                sampled_peak_bytes=-1 / 9,
                forward_peak_bytes=0.25,
            ),
        )
        self.assertEqual(result["native"]["fraction_vs_cast"]["matrix_flops"], -0.5)
        self.assertFalse(any(result["rows"]["cast"]["delta_vs_cast"].values()))

    def test_tied_points_stay_on_frontier_and_input_order_is_irrelevant(self):
        rows = {name: record(64, 48) for name in sample()}
        rows["body"]["extra"] = object()
        report = compare(dict(reversed(list(rows.items()))))
        self.assertEqual(report, compare(rows))
        self.assertEqual(report["frontier"], list(sample())[1:])
        self.assertEqual(report["ties"], [list(sample())[1:]])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(rows["native"], record(64, 48))

    def test_one_byte_difference_survives_fractional_rounding(self):
        size = 2**60
        rows = {name: record(size, size) for name in sample()}
        rows["layer1"]["sampled_peak_bytes"] -= 1
        result = compare(rows)
        self.assertEqual(result["frontier"], ["layer1"])
        self.assertEqual(
            result["rows"]["layer1"]["fraction_vs_cast"]["sampled_peak_bytes"], -1 / size
        )

    def test_reject_invalid_inventory_and_missing_fields(self):
        missing = sample()
        del missing["native"]
        for invalid in (
            None,
            list(sample()),
            missing,
            dict(sample(), another=record(50, 50)),
            dict(sample(), local=None),
        ):
            with self.assertRaises(ValueError):
                compare(invalid)
        for key in sample()["native"]:
            rows = sample()
            del rows["cast"][key]
            with self.assertRaises(ValueError):
                compare(rows)

    def test_require_positive_integers_and_consistent_accounting(self):
        for key in sample()["native"]:
            for bad in (True, False, 0, -1, 1.0, float("nan"), float("inf"), None, "20"):
                rows = sample()
                rows["body"][key] = bad
                with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                    compare(rows)
        for change in (
            dict(forward_matrix_flops=19),
            dict(matrix_flops=20),
            dict(matrix_flops=19),
            dict(forward_peak_bytes=41),
        ):
            rows = sample()
            rows["native"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(rows)
