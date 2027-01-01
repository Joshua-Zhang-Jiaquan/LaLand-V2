import copy
import unittest
from stage_account import ARMS, FIRST, QUOTAS, ROOT, calculate, meta, read


class Clocks(unittest.TestCase):
    def setUp(self):
        self.batch = read(ROOT / "stage_account/evidence.json")

    def test_initial(self):
        rows = {k: [dict(self.batch[k][0], billed_ms=None)] for k in ARMS}
        status, spent, held = calculate(rows)
        self.assertAlmostEqual(held["screen"], 256.0)
        self.assertAlmostEqual(
            sum(spent.values()), FIRST["cost"]["campaign_before"] + (1425 + 85) * 8 / 3600
        )
        self.assertAlmostEqual(
            sum(r["eligible"] for r in status.values()), 132.2453, places=4
        )
        self.assertAlmostEqual(
            sum(r["excluded"] for r in status.values()), 98.5611, places=4
        )

    def test_observation(self):
        status, spent, held = calculate(self.batch)
        for a, r in status.items():
            self.assertAlmostEqual(
                r["eligible"] + r["excluded"] if r["stop"] > 8954 else r["eligible"],
                meta(a, r["stop"])["cumulative_optimizer_gpu_hours"],
            )
        self.assertLessEqual(
            sum(spent.values()) + sum(held.values()), sum(QUOTAS.values())
        )

    def test_inconsistent(self):
        for bad in [
            dict(billed_ms=None),
            dict(parent="b" * 64),
            dict(through=11002),
            dict(minutes=True),
            dict(billed_ms=1),
            dict(billed_ms=480 * 60000 + 1),
            dict(review=""),
            dict(evidence=self.batch["F2"][0]["evidence"]),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                damaged = copy.deepcopy(self.batch)
                damaged["F1"][0].update(bad)
                calculate(damaged)

    def test_unregistered(self):
        with self.assertRaises(ValueError):
            calculate(dict(self.batch, X1=self.batch["F2"]))
