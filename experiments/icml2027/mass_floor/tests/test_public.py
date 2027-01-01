"""Public-facing arithmetic checks on complete null and corrupted panels."""

from copy import deepcopy
import unittest

import numpy as np

from mass_floor import stats, table
from restart_audit import read


def example(n):
    shape = (n, 2, 3, 256)
    rules = table.NEAR + (("filtered",) if n == 36 else ())
    result = stats.summarize({k: np.ones(shape) for k in rules}, primary=(n == 20))
    result["observed"] = dict(
        targets=n * 512,
        recipients=2 * n,
        changed=0,
        partial_overlap=0,
        takes_full=0,
        largest_gap=0.0,
        lowest_allowance=table.C,
        mean_weight_over_changes=None,
        max_error={k: 0.0 for k in (*table.NEAR, "gap", "alpha", "allowance")},
    )
    return result


class Verification(unittest.TestCase):
    def test_zero_retained(self):
        for n in (36, 20):
            table.validate(example(n), n, n == 20)

    def test_corrupt(self):
        panel = example(20)
        for path, value in (
            (("contrasts", "exchanged", "band95"), [1.0, 1.0]),
            (("contrasts", "cap", "ci95"), [1.0, 2.0]),
            (("criteria", "useful_beyond_131k"), True),
            (("levels", "full", "intact", "positive"), 21),
            (("levels", "half", "intact", "mean"), 2.0),
            (("risk", "cap", "intact", "max_interval"), 0.3),
            (("observed", "targets"), 100),
            (("observed", "largest_gap"), 1.001),
            (("observed", "max_error", "alpha"), 1e-6),
        ):
            with self.subTest(path=path):
                copy = deepcopy(panel)
                x = copy
                for key in path[:-1]:
                    x = x[key]
                x[path[-1]] = value
                with self.assertRaises(ValueError):
                    table.validate(copy, 20, True)

    def test_greedy_summary(self):
        record = read(table.HERE / "greedy-10882.json", table.DENSE)
        self.assertEqual(record["method"], "mass-floor-v1")
        self.assertEqual(record["step"], 10882)
        self.assertFalse(record["eligible_for_selection"])
        self.assertEqual(
            {(r["precision"], r["queries"]) for r in record["results"]},
            {(s, q) for s in ("fp32", "bf16") for q in (1, 2)},
        )
        for r in record["results"]:
            self.assertEqual(r["greedy_mismatches"], 0)
            self.assertEqual(r["lookups"], 12)
            self.assertLess(r["max_dense_nats"], 1e-10)
            self.assertTrue(
                r["admitted"] > 0 and r["native_base_id_match"] and r["replay_equal"]
            )
