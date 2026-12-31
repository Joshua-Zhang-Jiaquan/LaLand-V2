"""Synthetic clocks and paired ordinary-language panels. No checkpoint files."""

from hashlib import sha256
import json
import unittest

import numpy as np

from boundary_snapshot import positions
from cost_language import paired
from terminal_effect import GRIDS, comparisons

ARMS = ("F1", "F2", "H1", "H2")


def fixture(step=11778):
    clocks, values = {}, {}
    for i, n in enumerate(GRIDS[step]):
        clocks[n], values[n] = {}, {}
        for j, a in enumerate(ARMS):
            clocks[n][a] = dict(
                credited_hours=30.0 + 10 * i + (0, 7.5, 3, 0)[j],
                trainer_hours=80.0 + 10 * i + (5, 0, 0, 3)[j],
                prefix_sha256=sha256(f"{a} {n}".encode()).hexdigest(),
            )
            values[n][a] = np.full((256, 4), (4.0, 3.0, 5.0, 4.0)[j])
    return clocks, values


class Terminal(unittest.TestCase):
    def test_both_directions_and_bracket_signs(self):
        clocks, values = fixture()
        values[11770]["F2"][:, 1] = 6.0
        values[11770]["F1"][:, 1] = 2.0
        result = comparisons(11778, clocks, values)
        json.dumps(result, allow_nan=False)
        a, b = result["F"]["credited_hours"], result["F"]["trainer_hours"]
        for record, free, point, base, corrected in (
            (a, "F2", 50.0, 50.0, 57.5),
            (b, "F1", 100.0, 105.0, 100.0),
        ):
            self.assertTrue(record["bracketed"])
            self.assertEqual(record["budget"], point)
            self.assertEqual(record["relative_overhead"], corrected / base - 1)
            self.assertEqual(record["overhead_hours"], corrected - base)
            self.assertEqual(record["positions"], 10**10)
            self.assertTrue(record["observed_signs_disagree"])
            self.assertTrue(record["caution"])
            self.assertFalse(record["first_interval"])
            for arm, span in record["brackets"].items():
                self.assertEqual(span["exact"], arm != free)
                w = (0.25 if free == "F2" else 0.5) if arm == free else 0.0
                self.assertEqual(span["later_weight"], w)
                self.assertEqual(span["earlier"], 11770 if arm == free else 11778)
                self.assertEqual(span["later"], 11778)
                self.assertEqual(span["earlier_positions"], positions(span["earlier"]))
                self.assertEqual(span["later_positions"], 10**10)
                self.assertEqual((1 - w) * span["earlier_cost"] + w * span["later_cost"], point)
        left, right = a["effects"], b["effects"]
        self.assertEqual(left["same"], right["same"])
        self.assertEqual(left["before"]["long"]["mean"], -2.0)
        self.assertEqual(right["before"]["long"]["mean"], -1.0)
        self.assertEqual(left["after"]["long"]["mean"], 1.0)
        self.assertEqual(left["interpolated"]["long"]["mean"], -1.25)
        self.assertEqual(left["interpolated"]["context"]["mean"], -2.25)
        self.assertEqual(left["interpolated"]["relative"]["ci95"], [-0.3125, -0.3125])
        # The two endpoint ratios average to -0.125. Interpolating NLLs gives zero.
        self.assertEqual(right["interpolated"]["relative"]["mean"], 0.0)
        self.assertFalse(right["interpolated"]["relative"]["positive_estimate"])
        self.assertFalse(result["H"]["credited_hours"]["caution"])

    def test_first_interval_unavailable_and_exact_start(self):
        clocks, values = fixture()
        for i, n in enumerate(GRIDS[11778]):
            clocks[n]["F2"]["credited_hours"] = 45.0 + 10 * i
            clocks[n]["H1"]["credited_hours"] = 51.0 + 10 * i
            clocks[n]["H2"]["trainer_hours"] = 100.0 + 10 * i
        result = comparisons(11778, clocks, values)
        first = result["F"]["credited_hours"]
        self.assertTrue(first["first_interval"] and first["caution"])
        self.assertFalse(first["observed_signs_disagree"])
        self.assertEqual(first["brackets"]["F2"]["earlier"], 11650)
        self.assertEqual(first["brackets"]["F2"]["later"], 11770)
        miss = result["H"]["credited_hours"]
        self.assertFalse(miss["bracketed"])
        self.assertIsNone(miss["brackets"]["H1"])
        self.assertEqual(miss["reason"], "before_first")
        self.assertGreater(miss["start_costs"]["H1"], miss["budget"])
        self.assertEqual(set(miss["effects"]), {"same"})
        self.assertTrue(miss["caution"])
        exact = result["H"]["trainer_hours"]
        self.assertTrue(exact["brackets"]["H2"]["exact"])
        self.assertEqual(exact["brackets"]["H2"]["earlier"], 11650)
        self.assertFalse(exact["first_interval"])
        self.assertEqual(exact["effects"]["before"], exact["effects"]["interpolated"])

    def test_tied_cost_and_threshold_conventions(self):
        clocks, values = fixture(11650)
        for n in clocks:
            clocks[n]["F2"]["credited_hours"] = clocks[n]["F1"]["credited_hours"]
            values[n]["F1"][:, 1] = 200.0
            values[n]["F2"][:, 1] = 199.0
        r = comparisons(11650, clocks, values)["F"]["credited_hours"]
        self.assertTrue(all(v["exact"] for v in r["brackets"].values()))
        self.assertFalse(r["caution"])
        self.assertEqual(r["effects"]["interpolated"], r["effects"]["same"])
        rel = r["effects"]["same"]["relative"]
        self.assertEqual(rel["mean"], 0.005)
        self.assertTrue(rel["positive_lower"] and rel["estimate_at_target"])
        self.assertFalse(rel["lower_above_target"])

    def test_resample_raw_parents_and_recompute_ratios(self):
        clocks, values = fixture(11394)
        rng = np.random.default_rng(634)
        for record in values.values():
            for x in record.values():
                x[:] = rng.uniform(0.4, 5, x.shape)
                x.flags.writeable = False
        result = comparisons(11394, clocks, values)
        done = values[11394]
        seen = result["F"]["trainer_hours"]["effects"]
        same = paired([done["F1"]] * 3, done["F2"], 0.0)["same"]
        for k, cell in same.items():
            self.assertAlmostEqual(seen["same"][k]["mean"], cell["mean"])
            np.testing.assert_allclose(seen["same"][k]["ci95"], cell["ci95"], rtol=0, atol=2e-12)
        one = (values[11392]["F1"] + done["F1"]) * 0.5
        two = done["F2"]
        sample = seen["interpolated"]
        rel = sample["relative"]
        self.assertAlmostEqual(rel["mean"], 1 - two[:, 1].mean() / one[:, 1].mean())
        self.assertGreater(abs(rel["mean"] - (1 - two[:, 1] / one[:, 1]).mean()), 1e-3)
        totals = np.zeros((10000, 3))
        rng = np.random.default_rng(42)
        for i, d in enumerate(("english", "chinese", "math", "qa")):
            obs = slice(64 * i, 64 * (i + 1))
            self.assertAlmostEqual(rel["by_domain"][d], 1 - two[obs, 1].mean() / one[obs, 1].mean())
            ids = 64 * i + rng.integers(64, size=(10000, 64))
            for j, v in enumerate((one[:, 1], two[:, 1], one[:, 0] - two[:, 0])):
                totals[:, j] += v[ids].mean(1) / 4
        a, b, short = totals.T
        for key, x in (
            ("long", a - b),
            ("short", short),
            ("context", a - b - short),
            ("relative", 1 - b / a),
        ):
            np.testing.assert_allclose(
                sample[key]["ci95"], np.quantile(x, [0.025, 0.975]), rtol=0, atol=2e-12
            )

    def test_fail_closed(self):
        for mutate in (
            lambda c, v: c.pop(11770),
            lambda c, v: v.update({11650: v.pop(11650)}),
            lambda c, v: c[11650].update(F1=c[11650].pop("F1")),
            lambda c, v: v[11778].pop("H2"),
            lambda c, v: c[11778]["F1"].update(prefix_sha256=c[11650]["H2"]["prefix_sha256"]),
            lambda c, v: c[11778]["F2"].update(prefix_sha256="z" * 64),
            lambda c, v: c[11778]["H1"].update(credited_hours=float("nan")),
            lambda c, v: c[11778]["F2"].update(credited_hours=200.0),
            lambda c, v: c[11770]["F1"].update(trainer_hours=85.0),
            lambda c, v: c[11650]["F1"].update(credited_hours=True),
            lambda c, v: v[11650].update(F1=v[11650]["F1"].astype(np.float32)),
            lambda c, v: v[11770].update(H1=np.ma.array(v[11770]["H1"])),
            lambda c, v: v[11770].update(H2=v[11770]["H2"][:255]),
            lambda c, v: v[11650]["F1"].fill(-1),
            lambda c, v: v[11650]["H2"].fill(np.inf),
            lambda c, v: v[11778]["F1"].fill(0.0),
        ):
            c, v = fixture()
            mutate(c, v)
            with self.assertRaises(ValueError):
                comparisons(11778, c, v)
        for step in (11770, 11778.0, True):
            with self.assertRaises(ValueError):
                comparisons(step, *fixture())
