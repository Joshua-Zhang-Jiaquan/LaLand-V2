import json
import unittest

from restart_audit import HERE, read
from restart_audit.projection import build, estimate


class PhaseTest(unittest.TestCase):
    def test_historical_ledger(self):
        d = build()
        self.assertEqual(
            json.loads(json.dumps(d, allow_nan=False)), read(HERE / "projection.json")
        )
        self.assertEqual(round(d["verified_at_admission"], 4), 132.2453)
        self.assertAlmostEqual(d["excluded_interrupted_optimizer_hours"], 98.5610735, 6)
        jobs = d["forecast"]
        self.assertFalse(jobs["observed_floor_met"])
        screen = jobs["scenarios"][0]["remaining_update_hours"]["screen"]
        self.assertAlmostEqual(
            d["hypothetical_after_65k"], d["verified_at_admission"] + screen
        )
        self.assertLess(d["hypothetical_after_65k"], 500)
        self.assertAlmostEqual(d["same_rate_total"], 669.4797388, 6)
        self.assertAlmostEqual(
            d["hypothetical_after_65k"]
            + d["minimum_uniform_later_time_multiplier"]
            * (d["same_rate_total"] - d["hypothetical_after_65k"]),
            500.0,
        )
        self.assertAlmostEqual(jobs["supplied_phase_headroom"]["screen"], 256.0)
        self.assertTrue(
            all(v > 0 for v in jobs["scenarios"][0]["projected_margin_hours"].values())
        )
        self.assertLess(jobs["scenarios"][1]["projected_margin_hours"]["finalist"], 0)

    def test_unchanged_profiles_and_clocks(self):
        def load():
            return [
                read(HERE.parent / f"efficiency_v4/through-{n}.json")
                for n in (8954, 9728)
            ] + [read(HERE / "reservation.json"), read(HERE / "stopped.json")]

        for idx, keys in (
            (1, ("measured", "F1", "stages", "65536", "profile_positions_per_second")),
            (2, ("cost", "maximum_added")),
            (3, ("reader", "H2", "retained_optimizer_h")),
        ):
            values = load()
            dest = values[idx]
            for k in keys[:-1]:
                dest = dest[k]
            dest[keys[-1]] += 1000
            with self.assertRaises(ValueError):
                estimate(*values)


if __name__ == "__main__":
    unittest.main()
