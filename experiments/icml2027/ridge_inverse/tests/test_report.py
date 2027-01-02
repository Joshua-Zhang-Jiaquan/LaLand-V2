"""Generated checks for fixed-head inverse updates and exact-solve comparisons."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ridge_inverse import report

PATHS = ("C2", "C4", "E", "I0", "I1")
PAIRS = (("C2", "I1"), ("C4", "I1"), ("I1", "E"), ("I0", "I1"), ("I0", "E"))
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")


def _generated():
    rng = np.random.default_rng(2391)
    shape = (64, 256)
    exact = rng.uniform(2., 4., shape)

    def noise():
        return rng.uniform(-1., 1., (64, 1)) + rng.uniform(-2., 2., shape)

    updated = exact + .00002 + .00001 * noise()
    loss = dict(C2=updated + .005 + .001 * noise(), C4=updated + .0001 * noise(),
                E=exact, I0=updated + .0003 + .0001 * noise(), I1=updated)
    hit = {p: rng.random(shape) < .45 for p in PATHS}
    # Match the top-one total while retaining many changes in both directions.
    hit["I1"] = np.roll(hit["E"], shift=1, axis=1)
    groups = rng.integers(4, size=shape, dtype=np.uint8)
    groups[::7] = 0
    groups[3::4] = 2
    return loss, hit, groups


def _reference(docs):
    # Count the sampled histories per draw and use weighted sums, independent
    # of width_trial's direct gather of the five document contrasts.
    rng = np.random.Generator(np.random.PCG64(177313))
    samples = np.empty((20000, 5))
    for start in range(0, 20000, 500):
        slots = rng.integers(16, size=(500, 4, 16))
        counts = np.zeros((500, 16, 4))
        np.add.at(counts, (np.arange(500)[:, None, None], slots, np.arange(4)[:, None]), 1.)
        samples[start:start+500] = counts.reshape(500, 64) @ docs.T / 64
    mean, sd = docs.mean(axis=1), samples.std(axis=0, ddof=1)
    maximum = (np.abs(samples - mean) / sd).max(axis=1)
    critical = np.percentile(maximum, 95)
    pointwise = np.percentile(samples, [2.5, 97.5], axis=0).T
    joint = mean[:, None] + critical * sd[:, None] * [-1, 1]
    return sd, critical, pointwise, joint


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _generated()
        cls.result = report.summarize(*cls.data)

    def test_only_five_effects_against_independent_resamples(self):
        self.assertEqual((report.PATHS, report.PAIRS), (PATHS, PAIRS))
        loss, hit, groups = self.data
        docs = np.array([(loss[a] - loss[b]).mean(axis=1) for a, b in PAIRS])
        sd, critical, pointwise, joint = _reference(docs)
        s = self.result
        self.assertEqual((s["documents"], s["targets"], s["draws"], s["seed"]), (64, 16384, 20000, 177313))
        self.assertEqual((len(s["effects"]), s["interactions"]), (5, []))
        self.assertAlmostEqual(s["critical"], critical, places=11)
        for i, (a, b) in enumerate(PAIRS):
            r = s["effects"][i]
            self.assertEqual((r["left"], r["right"]), (a, b))
            self.assertAlmostEqual(r["sd"], sd[i], places=14)
            assert_allclose(r["pointwise"], pointwise[i], rtol=0., atol=1.e-14)
            assert_allclose(r["simultaneous"], joint[i], rtol=0., atol=1.e-14)
            for d, ix in [(None, slice(None)), *((d, slice(j, None, 4)) for j, d in enumerate(DOMAINS))]:
                c = r if d is None else r["by_domain"][d]
                v = docs[i, ix]
                self.assertAlmostEqual(r["mean"] if d is None else r["domains"][d], v.mean(), places=14)
                self.assertEqual((c["wins"], c["ties"], c["losses"]),
                                 ((v > 0).sum(), (v == 0).sum(), (v < 0).sum()))
                up, down = ~hit[a][ix] & hit[b][ix], hit[a][ix] & ~hit[b][ix]
                self.assertEqual((c["fixed"], c["broken"]), (up.sum(), down.sum()))
                for j, name in enumerate(GROUPS):
                    g = c["groups"][name]
                    select = groups[ix] == j
                    values = (loss[a][ix] - loss[b][ix])[select]
                    self.assertEqual(g["targets"], select.sum())
                    self.assertAlmostEqual(g["contribution"], values.sum() / select.size, places=14)
                    self.assertEqual((g["fixed"], g["broken"]), (up[select].sum(), down[select].sum()))
                    if values.size:
                        self.assertAlmostEqual(g["gain"], values.mean(), places=14)
                    else:
                        self.assertIsNone(g["gain"])

    def test_scores_and_rendering_survive_json(self):
        loss, hit, _ = self.data
        s = json.loads(json.dumps(self.result, allow_nan=False, sort_keys=True))
        self.assertIs(report.validate(s), s)
        table = report.render(s)
        self.assertEqual(table, report.render(self.result))
        for p, r in zip(PATHS, s["losses"], strict=True):
            self.assertEqual((r["path"], r["correct"]), (p, hit[p].sum()))
            self.assertAlmostEqual(r["mean"], loss[p].mean(), places=13)
            for i, d in enumerate(DOMAINS):
                self.assertEqual(r["by_domain"][d], hit[p][i::4].sum())
                self.assertAlmostEqual(r["domains"][d], loss[p][i::4].mean(), places=13)
        for a, b in PAIRS:
            self.assertIn(f"{a} − {b}", table)
        self.assertIn("20,000", table)
        self.assertIn("0.0001", table)

    def test_strict_limits_and_independent_correction(self):
        self.assertTrue(all(self.result["checks"].values()))
        rows = deepcopy(self.result["effects"])
        rows[0]["mean"] = .003
        rows[2]["simultaneous"][1] = float(np.nextafter(.0001, 0.))
        self.assertTrue(report._checks(rows)["numerical"])
        for i, field, value in ((0, "mean", float(np.nextafter(.003, 0.))),
                                (0, "simultaneous", [0., .01]), (2, "simultaneous", [0., .0001]),
                                (3, "simultaneous", [0., .001]), (0, "descriptive", True),
                                (2, "descriptive", True), (3, "descriptive", True)):
            changed = deepcopy(rows)
            changed[i][field] = value
            checks = report._checks(changed)
            self.assertEqual((checks["numerical"], checks["correction"]), (i == 3, i != 3))

    def test_two_hits_in_either_direction_and_many_cancellations(self):
        baseline = self.result["effects"][2]
        self.assertGreater(baseline["fixed"], 1000)
        self.assertEqual(baseline["fixed"], baseline["broken"])
        for change in (-3, -2, 2, 3):
            loss, hit, groups = _generated()
            flat = hit["I1"].reshape(-1)
            flat[np.flatnonzero(flat == (change < 0))[:abs(change)]] = change > 0
            self.assertEqual(int(flat.sum()) - int(hit["E"].sum()), change)
            s = report.summarize(loss, hit, groups)
            self.assertEqual(s["checks"]["numerical"], abs(change) == 2)
            self.assertTrue(s["checks"]["correction"])

    def test_constant_effects_and_no_substitute(self):
        x, h, g = _generated()
        x["I0"] = x["I1"].copy()
        s = report.summarize(x, h, g)
        self.assertTrue(s["checks"]["numerical"])
        self.assertFalse(s["checks"]["correction"])
        x["I1"] = x["E"].copy()
        s = report.summarize(x, h, g)
        self.assertTrue(s["checks"]["correction"])
        self.assertFalse(s["checks"]["numerical"])
        for p in PATHS:
            x[p][:] = 3. if p in ("I1", "E") else 3.25
        x["C2"][1::4] += .125
        s = report.summarize(x, h, g)
        self.assertIsNone(s["critical"])
        self.assertFalse(s["checks"]["numerical"] or s["checks"]["correction"])
        self.assertIn("†", report.render(s))

    def test_invalid_arrays(self):
        x, h, g = _generated()
        self.assertEqual(report.summarize(x, h, g.astype(np.int16)), self.result)
        for bad in (g.astype(bool), g.astype(float), g[:-1], np.ma.array(g),
                    g.astype(np.int16)-1, g.astype(np.uint16)+256):
            with self.assertRaises(ValueError):
                report.summarize(x, h, bad)
        for src, bad in ((x, x["E"].astype(np.float32)), (h, h["E"].astype(int)), (h, h["E"][:-1]),
                         (h, np.ma.array(h["E"])), (x, -x["E"]), (x, np.full_like(x["E"], np.nan))):
            old, src["E"] = src["E"], bad
            with self.assertRaises(ValueError):
                report.summarize(x, h, g)
            src["E"] = old
        with self.assertRaises(ValueError):
            report.summarize(dict(x, extra=x["E"]), h, g)
        del h["I1"]
        with self.assertRaises(ValueError):
            report.summarize(x, h, g)

    def test_altered_public_summary(self):
        for change in (
            lambda s: s.update(draws=10000),
            lambda s: s.update(records=[]),
            lambda s: s["effects"].reverse(),
            lambda s: s["losses"][2].update(correct=1),
            lambda s: s["effects"][0].update(sd=float("inf")),
            lambda s: s["effects"][1].update(pointwise=[1., -1.]),
            lambda s: s["effects"][2].update(simultaneous=[0., .0001]),
            lambda s: s["effects"][3]["by_domain"]["English"].update(fixed=0),
            lambda s: s["effects"][4]["groups"]["inside"].update(contribution=0.),
            lambda s: s["effects"][4]["groups"]["inside"].update(targets=None),
            lambda s: s["checks"].update(numerical=False),
            lambda s: s["checks"].update(hits=1),
            lambda s: s["checks"].update(correction=False),
        ):
            invalid = deepcopy(self.result)
            change(invalid)
            with self.assertRaises(ValueError):
                report.render(invalid)

    def test_group_change_hidden_by_correct_pooled_totals(self):
        invalid = deepcopy(self.result)
        r = invalid["effects"][4]
        for piece in (r, r["by_domain"]["English"]):
            piece["groups"]["inside"]["fixed"] += 1
            piece["groups"]["boundary"]["fixed"] -= 1
        with self.assertRaisesRegex(ValueError, "grouped hit transitions"):
            report.validate(invalid)

    def test_grouped_loss_change_hidden_by_correct_domain_means(self):
        invalid = deepcopy(self.result)
        row = invalid["effects"][4]
        for piece, n in ((row, 16384), (row["by_domain"]["English"], 4096)):
            for name, delta in (("inside", .125), ("boundary", -.125)):
                g = piece["groups"][name]
                g["contribution"] += delta / n
                g["gain"] += delta / g["targets"]
        with self.assertRaisesRegex(ValueError, "aggregate gain"):
            report.validate(invalid)

    def test_last_bit_of_unrounded_limit(self):
        invalid = deepcopy(self.result)
        band = invalid["effects"][2]["simultaneous"]
        band[1] = float(np.nextafter(band[1], 0.))
        with self.assertRaisesRegex(ValueError, "simultaneous limit"):
            report.validate(invalid)


if __name__ == "__main__":
    unittest.main()
