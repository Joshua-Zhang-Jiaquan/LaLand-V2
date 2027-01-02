"""Generated checks of the joint ridge decision and its full-denominator far slices."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ridge_binding import report

PAIRS = ("O E", "D E", "T E", "C1 E", "C2 E", "C4 E", "C8 E", "C2 C4", "P E", "L E", "R E")
DOMAINS = ("English", "Chinese", "math", "QA")


def _generated():
    rng = np.random.default_rng(907)
    shape = (64, 256)
    baseline = rng.uniform(2., 4., shape)
    shifts = dict(O=.08, D=.06, T=.011, C1=.012, C2=.007, C4=.0008, C8=.00012,
                  E=0., P=.031, L=.025, R=.024)
    loss = {p: baseline + delta + rng.uniform(-.0001, .0001, (64, 1))
            + rng.uniform(-.0002, .0002, shape) for p, delta in shifts.items()}
    hit = {p: rng.random(shape) < .45 for p in shifts}
    groups = rng.integers(4, size=shape, dtype=np.uint8)
    groups[::5] = 0
    return loss, hit, groups


def _reference(x, groups):
    changes = [x[a] - x[b] for a, b in (p.split() for p in PAIRS)]
    docs = [y.mean(1) for y in changes]
    docs.extend((y * (groups == 2)).sum(1) / 256 for y in changes[-3:])
    # Gather document frequencies independently of width_trial's indexed means.
    rng = np.random.default_rng(177313)
    freq = np.zeros((64, 20000))
    for i in range(0, 20000, 500):
        indices = 4 * rng.integers(16, size=(500, 4, 16)) + np.arange(4)[:, None]
        np.add.at(freq, (indices, np.arange(i, i+500)[:, None, None]), 1.)
    draws = np.asarray(docs) @ freq / 64
    sd = draws.std(1, ddof=1)
    mean = np.mean(docs, axis=1)
    maximum = np.max(np.abs(draws - mean[:, None]) / sd[:, None], axis=0)
    critical = np.quantile(maximum, .95)
    pointwise = np.quantile(draws, [.025, .975], axis=1).T
    joint = mean[:, None] + critical * sd[:, None] * [-1, 1]
    return docs, sd, critical, pointwise, joint


class TestBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _generated()
        cls.result = report.summarize(*cls.data)

    def test_all_contrasts_and_intervals(self):
        loss, hit, groups = self.data
        docs, sd, critical, pointwise, joint = _reference(loss, groups)
        s = self.result
        self.assertTrue(all(s["checks"].values()))
        self.assertEqual(len(s["effects"]), 14)
        self.assertAlmostEqual(s["critical"], critical, places=11)
        for i, (value, r) in enumerate(zip(docs, s["effects"], strict=True)):
            a, b = (PAIRS + PAIRS[-3:])[i].split()
            self.assertEqual((r["left"], r["right"]), (a, b))
            self.assertAlmostEqual(r["mean"], value.mean(), places=13)
            self.assertAlmostEqual(r["sd"], sd[i], places=13)
            assert_allclose(r["pointwise"], pointwise[i], rtol=0., atol=1.e-13)
            assert_allclose(r["simultaneous"], joint[i], rtol=0., atol=1.e-13)
            mask = True if i < 11 else groups == 2
            if i >= 11:
                self.assertEqual(r["targets"], mask.sum())
                self.assertEqual(r["denominator"], 16384)
                self.assertEqual(r["group"], "far")
            up, down = mask & ~hit[a] & hit[b], mask & hit[a] & ~hit[b]
            self.assertEqual((r["fixed"], r["broken"]), (up.sum(), down.sum()))
            self.assertEqual(r["wins"], int((value > 0).sum()))
            self.assertEqual(r["ties"], int((value == 0).sum()))
            self.assertEqual(r["losses"], int((value < 0).sum()))
            for j, d in enumerate(DOMAINS):
                self.assertAlmostEqual(r["domains"][d], value[j::4].mean(), places=13)
                self.assertEqual(r["by_domain"][d]["fixed"], up[j::4].sum())
                self.assertEqual(r["by_domain"][d]["broken"], down[j::4].sum())

    def test_scores_and_json(self):
        loss, hit, _ = self.data
        for r in self.result["losses"]:
            key = r["path"]
            self.assertAlmostEqual(r["mean"], loss[key].mean(), places=13)
            self.assertEqual(r["correct"], hit[key].sum())
            for i, d in enumerate(DOMAINS):
                self.assertEqual(r["by_domain"][d], hit[key][i::4].sum())
                self.assertAlmostEqual(r["domains"][d], loss[key][i::4].mean(), places=13)
        public = json.loads(json.dumps(self.result, allow_nan=False, sort_keys=True))
        self.assertIs(report.validate(public), public)
        table = report.render(public)
        self.assertEqual(table, report.render(self.result))
        self.assertIn("16,384", table)
        self.assertIn("C2 − C4", table)
        self.assertIn("R − E · far", table)

    def test_every_older_binding_requirement_matters(self):
        for path in ("P", "L", "R"):
            loss, hit, groups = _generated()
            far = groups == 2
            loss[path][far] = loss["E"][far]
            s = report.summarize(loss, hit, groups)
            self.assertTrue(s["checks"][path])
            self.assertFalse(s["checks"][path+"_far"])
            self.assertFalse(s["checks"]["older_binding"])
            self.assertTrue(s["checks"]["four_step"])
            loss[path][far] += .006
            loss[path][~far] = loss["E"][~far]
            s = report.summarize(loss, hit, groups)
            self.assertFalse(s["checks"][path])
            self.assertTrue(s["checks"][path+"_far"])
            self.assertFalse(s["checks"]["older_binding"])

    def test_approximation_has_its_own_decision(self):
        x, h, g = _generated()
        x["C4"] += .002
        checks = report.summarize(x, h, g)["checks"]
        self.assertTrue(checks["older_binding"] and checks["C4_improves"])
        self.assertFalse(checks["C4_retains"] or checks["four_step"])
        x["C4"] -= .002
        x["C2"] = .9*x["C4"] + .1*x["C2"]
        checks = report.summarize(x, h, g)["checks"]
        self.assertTrue(checks["older_binding"] and checks["C4_retains"])
        self.assertFalse(checks["C4_improves"] or checks["four_step"])

    def test_threshold_direction(self):
        rows = deepcopy(self.result["effects"])
        rows[5]["simultaneous"][1] = .002
        self.assertFalse(report._checks(rows)["four_step"])
        rows[5]["simultaneous"][1] = float(np.nextafter(.002, 0.))
        rows[7]["mean"] = .002
        rows[8]["mean"] = .010
        self.assertTrue(all(report._checks(rows).values()))
        rows[7]["simultaneous"][0] = 0.
        rows[13]["simultaneous"][0] = 0.
        self.assertFalse(report._checks(rows)["four_step"])
        self.assertFalse(report._checks(rows)["older_binding"])

    def test_fixed_and_variable_masks_with_constant_direct_rows(self):
        x, h, g = _generated()
        for path in x:
            x[path][:] = 3. if path == "E" else 3.25
        g[:] = 1
        s = report.summarize(x, h, g)
        self.assertTrue(all(r["descriptive"] for r in s["effects"]))
        self.assertIsNone(s["critical"])
        self.assertFalse(any(s["checks"].values()))
        self.assertIn("†", report.render(s))
        for r in s["effects"][11:]:
            self.assertEqual((r["targets"], r["ties"], r["mean"]), (0, 64, 0.))
        # Only the masked rows vary. They still enter the shared family.
        g[::3, :2] = 2
        s = report.summarize(x, h, g)
        self.assertIsNotNone(s["critical"])
        self.assertFalse(s["checks"]["older_binding"])

    def test_incomplete_or_invalid_inputs(self):
        x, h, g = _generated()
        self.assertEqual(self.result, report.summarize(x, h, g.astype(np.int16)))
        for bad in (g.astype(bool), g.astype(float), g[:-1], np.ma.array(g),
                    g.astype(np.int16)-1, g.astype(np.uint16)+256):
            with self.assertRaises(ValueError):
                report.summarize(x, h, bad)
        for src, bad in ((x, x["P"].astype(np.float32)), (h, h["P"].astype(int)),
                         (h, h["P"][:-1]), (h, np.ma.array(h["P"])), (x, -x["P"]),
                         (x, np.full_like(x["P"], np.nan))):
            old, src["P"] = src["P"], bad
            with self.assertRaises(ValueError):
                report.summarize(x, h, g)
            src["P"] = old
        with self.assertRaises(ValueError):
            report.summarize(dict(x, extra=x["D"]), h, g)
        del h["D"]
        with self.assertRaises(ValueError):
            report.summarize(x, h, g)

    def test_tampering(self):
        for change in (
            lambda s: s.update(seed=1),
            lambda s: s.update(token_ids=[]),
            lambda s: s["losses"][0].update(correct=1),
            lambda s: s["effects"].reverse(),
            lambda s: s["effects"][1].pop("pointwise"),
            lambda s: s["effects"][2].update(sd=float("nan")),
            lambda s: s["effects"][3].update(pointwise=[1., -1.]),
            lambda s: s["effects"][5].update(simultaneous=[-.002, .002]),
            lambda s: s["effects"][8]["groups"]["far"].update(contribution=0.),
            lambda s: s["effects"][10]["by_domain"]["math"].update(wins=4),
            lambda s: s["effects"][11].update(targets=16384),
            lambda s: s["effects"][11].update(denominator=1064),
            lambda s: s["effects"][12].update(fixed=0),
            lambda s: s["effects"][13].update(group="unseen"),
            lambda s: s["checks"].update(four_step=1),
            lambda s: s["checks"].update(older_binding=False),
        ):
            invalid = deepcopy(self.result)
            change(invalid)
            with self.assertRaises(ValueError):
                report.validate(invalid)


if __name__ == "__main__":
    unittest.main()
