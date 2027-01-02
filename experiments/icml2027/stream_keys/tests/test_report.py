"""Independent generated checks for the continuation-key aggregate."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from history_profile import bucket
from stream_keys import report


def _panel():
    rng = np.random.default_rng(1043)
    shape = (64, 256)
    base = rng.uniform(2., 4., shape)
    shifts = dict(GL=.052, GS=.026, GF=.017, GR=-.006, S0=.018, F0=.007, R0=0., C=.081)
    loss = {p: base + d + rng.uniform(-.002, .002, (64, 1)) + rng.uniform(-.002, .002, shape)
            for p, d in shifts.items()}
    hit = {p: rng.random(shape) < .45 for p in shifts}
    hit["R0"] = hit["GL"] | (rng.random(shape) < .017)
    for k in ("S0", "F0", "R0"):
        loss[k][:, 0] = loss["GL"][:, 0]
        hit[k][:, 0] = hit["GL"][:, 0]
    groups = rng.integers(4, size=shape, dtype=np.uint8)
    groups[::3] = 0  # Histories with no far repeats and no first occurrences.
    return loss, hit, groups


def _expected(x, groups):
    pairs = ("GL R0", "GR R0", "C R0", "GL S0", "GS S0", "GL F0", "GF F0", "S0 F0", "F0 R0")
    docs = [(x[a]-x[b]).mean(1) for a, b in (p.split() for p in pairs)]
    value = x["GL"] - x["R0"]
    docs.extend((value[:, :32].mean(1), value[:, 32:].mean(1)))
    docs.extend((value * (groups == k)).sum(1) / 256 for k in (2, 3))
    return np.array(docs)


def _reference(values):
    # Count the multiplicity of each document in each draw, then use a
    # matrix product instead of width_trial's direct document gathering.
    rng = np.random.default_rng(177313)
    counts = np.zeros((64, 20000))
    for start in range(0, 20000, 500):
        ids = rng.integers(16, size=(500, 4, 16)) * 4 + np.arange(4)[:, None]
        np.add.at(counts, (ids, np.arange(start, start+500)[:, None, None]), 1.)
    draws = values @ counts / 64
    sd = draws.std(1, ddof=1)
    center = values.mean(1)
    maximum = np.max(np.abs(draws - center[:, None]) / sd[:, None], axis=0)
    q = np.quantile(maximum, .95)
    return q, sd, np.quantile(draws, [.025, .975], axis=1).T, center[:, None] + q*sd[:, None]*[-1, 1]


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _panel()
        cls.summary = report.summarize(*cls.data)

    def test_bucket_definition(self):
        ids = np.zeros(16384, np.uint32)
        ids[[12031, 12033, 12489]] = [12, 13, 14]
        ids[16128:16133] = [12, 13, 14, 15, 12]
        labels = bucket(ids)
        self.assertEqual(labels.dtype, np.uint8)
        # The first two gaps are exactly 4,097 and 4,096 tokens.
        assert_array_equal(labels[:5], [2, 1, 0, 3, 0])

    def test_full_family(self):
        loss, _, groups = self.data
        expected = _expected(loss, groups)
        s = self.summary
        self.assertEqual(len(s["effects"]), 13)
        self.assertTrue(all(s["checks"].values()))
        q, sd, limits, joint = _reference(expected)
        self.assertAlmostEqual(s["critical"], q, places=11)
        for i, (doc, row) in enumerate(zip(expected, s["effects"], strict=True)):
            self.assertAlmostEqual(row["mean"], doc.mean(), places=14)
            self.assertAlmostEqual(row["sd"], sd[i], places=14)
            assert_allclose(row["pointwise"], limits[i], atol=1.e-13, rtol=0.)
            assert_allclose(row["simultaneous"], joint[i], atol=1.e-13, rtol=0.)
            self.assertEqual(row["wins"], (doc > 0).sum())
            self.assertEqual(row["ties"], (doc == 0).sum())
            self.assertEqual(row["losses"], (doc < 0).sum())
            for j, name in enumerate(("English", "Chinese", "math", "QA")):
                self.assertAlmostEqual(row["domains"][name], doc[j::4].mean(), places=14)
        self.assertEqual([r["denominator"] for r in s["effects"][9:]],
                         [64*32, 64*224, 64*256, 64*256])

    def test_hits_and_masks(self):
        loss, hit, groups = self.data
        for row in self.summary["losses"]:
            p = row["path"]
            self.assertAlmostEqual(row["mean"], loss[p].mean(), places=13)
            self.assertEqual(row["correct"], int(hit[p].sum()))
            for i, d in enumerate(("English", "Chinese", "math", "QA")):
                self.assertEqual(row["by_domain"][d], int(hit[p][i::4].sum()))
        mask = np.arange(256) < 32
        for i, row in enumerate(self.summary["effects"]):
            a, b = hit[row["left"]], hit[row["right"]]
            use = True if i < 9 else (mask, ~mask, groups == 2, groups == 3)[i-9]
            self.assertEqual(row["fixed"], int(np.sum(use & ~a & b)))
            self.assertEqual(row["broken"], int(np.sum(use & a & ~b)))

    def test_constant_by_domain_and_empty_groups(self):
        values = np.full((64, 256), 2.)
        x = {p: values.copy() for p in report.PATHS}
        x["GL"][:, 1:] += (np.arange(64) % 4 + 1)[:, None] / 8.
        x["C"][:, 1:] += .25
        x["F0"][:, 1:] += .125
        s = report.summarize(x, dict.fromkeys(x, values > 0), np.zeros_like(values, np.int16))
        self.assertIsNone(s["critical"])
        self.assertTrue(all(r["descriptive"] for r in s["effects"]))
        self.assertTrue(s["checks"]["hits"])
        self.assertFalse(any(s["checks"][k] for k in ("lexical", "calibrated", "retention",
                                                        "primary", "revision")))
        for row in s["effects"][-2:]:
            self.assertEqual((row["targets"], row["mean"], row["ties"]), (0, 0., 64))
        self.assertIn("†", report.render(s))

    def test_decision_direction_and_hits(self):
        x, h, g = _panel()
        # A more accurate GR makes the retention contrast negative.
        x["GR"] -= .03
        s = report.summarize(x, h, g)
        self.assertLess(s["effects"][1]["mean"], -.02)
        self.assertFalse(s["checks"]["retention"])
        self.assertFalse(s["checks"]["primary"])
        self.assertTrue(s["checks"]["revision"])
        x["GR"] += .03
        h["R0"][:, 1:] = False
        s = report.summarize(x, h, g)
        self.assertFalse(s["checks"]["hits"])
        self.assertFalse(s["checks"]["primary"])
        self.assertTrue(s["checks"]["revision"])

    def test_boundary_checks(self):
        e = deepcopy(self.summary["effects"])
        e[0]["mean"], e[2]["mean"], e[8]["mean"] = .010, .010, .002
        self.assertTrue(all(report._checks(e).values()))
        e[1]["simultaneous"][0] = -.020
        self.assertFalse(report._checks(e)["primary"])
        e[1]["simultaneous"][0] = float(np.nextafter(-.020, 0.))
        self.assertTrue(report._checks(e)["primary"])
        e[0]["simultaneous"][0] = 0.
        self.assertFalse(report._checks(e)["primary"])
        e[8]["mean"] = .001999999
        self.assertFalse(report._checks(e)["revision"])

    def test_reject_changed_first_predictions_and_bad_inputs(self):
        x, h, g = _panel()
        for k in ("S0", "F0", "R0"):
            for panel in (x, h):
                before = panel[k]
                panel[k] = before.copy()
                panel[k][63, 0] = np.nextafter(before[63, 0], np.inf) if panel is x else not before[63, 0]
                with self.assertRaisesRegex(ValueError, "first prediction"):
                    report.summarize(x, h, g)
                panel[k] = before
        for bad in (g.astype(float), g.astype(bool), g[:-1], g.astype(np.int32)-1,
                    g.astype(np.uint16)+256, np.ma.array(g)):
            with self.assertRaises(ValueError):
                report.summarize(x, h, bad)
        for panel, bad in ((x, x["C"].astype(np.float32)), (x, x["C"][:-1]), (h, h["C"].astype(int)),
                           (x, -x["C"]), (x, np.full(g.shape, np.nan)), (h, np.ma.array(h["C"]))):
            original, panel["C"] = panel["C"], bad
            with self.assertRaises(ValueError):
                report.summarize(x, h, g)
            panel["C"] = original
        with self.assertRaises(ValueError):
            report.summarize(dict(x, extra=x["C"]), h, g)
        del h["C"]
        with self.assertRaises(ValueError):
            report.summarize(x, h, g)

    def test_json_and_validation(self):
        public = json.loads(json.dumps(self.summary, allow_nan=False, sort_keys=True))
        self.assertIs(report.validate(public), public)
        self.assertEqual(report.render(public), report.render(self.summary))
        self.assertIn("16,384", report.render(public))
        self.assertIn("GL − R0, 32–255", report.render(public))
        for change in (
            lambda s: s.update(draws=19999),
            lambda s: s.update(target_ids=[]),
            lambda s: s["effects"].reverse(),
            lambda s: s["effects"][0].pop("descriptive"),
            lambda s: s["effects"][0].update(sd=float("nan")),
            lambda s: s["effects"][1].update(simultaneous=[-.2, .2]),
            lambda s: s["effects"][2].update(pointwise=[2., 1.]),
            lambda s: s["effects"][3].update(wins=1),
            lambda s: s["effects"][5]["groups"]["far"].update(contribution=.5),
            lambda s: s["effects"][9].update(denominator=64*256),
            lambda s: s["effects"][10].update(broken=10),
            lambda s: s["effects"][11].update(mean=0.),
            lambda s: s["effects"][12].update(segment="far"),
            lambda s: s["losses"][0].update(correct=1),
            lambda s: s["losses"][1]["domains"].update(English=0.),
            lambda s: s["checks"].update(revision=False),
            lambda s: s["checks"].update(primary=1),
        ):
            other = deepcopy(public)
            change(other)
            with self.assertRaises(ValueError):
                report.validate(other)


if __name__ == "__main__":
    unittest.main()
