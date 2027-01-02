"""Generated panel checks for the eleven fixed-list comparisons."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from list_student import report

PATHS = ("S", "N", "A", "M", "Q", "O", "X")
PAIRS = (("S", "M"), ("N", "M"), ("A", "M"), ("S", "A"), ("S", "N"),
         ("S", "Q"), ("Q", "M"), ("O", "M"), ("M", "X"))
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")


def _generated():
    rng = np.random.default_rng(3274)
    shape = (64, 256)
    base = rng.uniform(2., 4., shape)
    offsets = dict(S=.024, N=.017, A=.009, M=0., Q=.005, O=.012, X=-.32)
    loss = {p: base + v + rng.uniform(-.006, .006, (64, 1)) + rng.uniform(-.04, .04, shape)
            for p, v in offsets.items()}
    hit = {p: rng.random(shape) < (.56 if p == "M" else .45) for p in PATHS}
    groups = rng.integers(4, size=shape, dtype=np.uint8)
    groups[::5] = 0
    groups[1::7, 2:] = 2
    groups[2::9, 8:] = 3
    return loss, hit, groups


def _reference(docs):
    # Form per-document frequencies in each stratum, independent of the
    # production bootstrap's gather of all eleven observations for every draw.
    rng = np.random.Generator(np.random.PCG64(177313))
    samples = np.empty((20000, 11))
    for start in range(0, 20000, 500):
        selected = rng.integers(16, size=(500, 4, 16))
        counts = np.zeros((500, 16, 4))
        np.add.at(counts, (np.arange(500)[:, None, None], selected, np.arange(4)[:, None]), 1.)
        samples[start:start+500] = counts.reshape(500, 64) @ docs.T / 64
    mean = docs.mean(axis=1)
    sd = samples.std(axis=0, ddof=1)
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

    def test_entire_family_against_independent_stratified_draws(self):
        self.assertEqual(report.PATHS, PATHS)
        self.assertEqual(report.PAIRS, PAIRS)
        loss, hit, groups = self.data
        pairs = (*PAIRS, ("S", "M"), ("S", "M"))
        masks = [np.ones_like(groups, dtype=bool)] * 9 + [groups == 2, groups == 3]
        docs = np.array([((loss[a] - loss[b]) * mask).sum(1) / 256
                         for (a, b), mask in zip(pairs, masks, strict=True)])
        s = self.result
        self.assertEqual((s["documents"], s["targets"], s["draws"], s["seed"]), (64, 16384, 20000, 177313))
        self.assertEqual((len(s["effects"]), s["interactions"]), (11, []))
        sd, critical, pointwise, joint = _reference(docs)
        self.assertAlmostEqual(s["critical"], critical, places=11)
        for i, r in enumerate(s["effects"]):
            (a, b), mask, values = pairs[i], masks[i], docs[i]
            self.assertEqual((r["left"], r["right"]), (a, b))
            self.assertAlmostEqual(r["mean"], values.mean(), places=13)
            self.assertAlmostEqual(r["sd"], sd[i], places=13)
            assert_allclose(r["pointwise"], pointwise[i], rtol=0., atol=1.e-13)
            assert_allclose(r["simultaneous"], joint[i], rtol=0., atol=1.e-13)
            fixed, broken = mask & ~hit[a] & hit[b], mask & hit[a] & ~hit[b]
            for d, ix in [(None, slice(None)), *((d, slice(j, None, 4)) for j, d in enumerate(DOMAINS))]:
                c = r if d is None else r["by_domain"][d]
                v = values[ix]
                self.assertAlmostEqual(r["mean"] if d is None else r["domains"][d], v.mean(), places=13)
                self.assertEqual((c["wins"], c["ties"], c["losses"]),
                                 ((v > 0).sum(), (v == 0).sum(), (v < 0).sum()))
                self.assertEqual((c["fixed"], c["broken"]), (fixed[ix].sum(), broken[ix].sum()))
                if i >= 9:
                    self.assertEqual(r["group"], ("far", "unseen")[i-9])
                    self.assertEqual((c["targets"], c["denominator"]), (mask[ix].sum(), mask[ix].size))
                    continue
                for k, name in enumerate(GROUPS):
                    g = c["groups"][name]
                    keep = groups[ix] == k
                    delta = (loss[a][ix] - loss[b][ix])[keep]
                    self.assertEqual(g["targets"], keep.sum())
                    self.assertAlmostEqual(g["contribution"], delta.sum() / keep.size, places=13)
                    self.assertAlmostEqual(g["gain"], delta.mean(), places=13)
                    self.assertEqual((g["fixed"], g["broken"]),
                                     (fixed[ix][keep].sum(), broken[ix][keep].sum()))

    def test_levels_and_json_round_trip(self):
        loss, hit, _ = self.data
        public = json.loads(json.dumps(self.result, allow_nan=False, sort_keys=True))
        self.assertIs(report.validate(public), public)
        table = report.render(public)
        self.assertEqual(table, report.render(self.result))
        for p, r in zip(PATHS, public["losses"], strict=True):
            self.assertEqual((r["path"], r["correct"]), (p, hit[p].sum()))
            self.assertAlmostEqual(r["mean"], loss[p].mean(), places=13)
            for i, d in enumerate(DOMAINS):
                self.assertEqual(r["by_domain"][d], hit[p][i::4].sum())
                self.assertAlmostEqual(r["domains"][d], loss[p][i::4].mean(), places=13)
                self.assertIn(f'{loss[p][i::4].mean():.6f} · {hit[p][i::4].sum():,}', table)
        for key in ("O − M", "M − X", "S − M · far repeats", "S − M · first mentions",
                    "16,384", "4,096", "20,000", "177313", "Advance M", "Candidate-specific"):
            self.assertIn(key, table)
        for r in public["effects"]:
            for d in DOMAINS:
                c = r["by_domain"][d]
                self.assertIn(f'{r["domains"][d]:+.6f} · {c["fixed"]:,} / {c["broken"]:,}', table)

    def test_independent_decisions_and_greedy_ties(self):
        self.assertTrue(all(self.result["checks"].values()))
        for p in ("S", "N", "A"):
            x, h, g = _generated()
            x[p] = x["M"] + .003 + np.arange(64)[:, None] / 1e5
            s = report.summarize(x, h, g)
            self.assertTrue(s["effects"][PATHS.index(p)]["simultaneous"][0] > 0)
            self.assertEqual(s["checks"]["advance"], p == "A")
            self.assertEqual(s["checks"]["specific"], p != "A")
        x, h, g = _generated()
        h["S"][:, :128], h["S"][:, 128:] = False, True
        h["M"] = ~h["S"]
        s = report.summarize(x, h, g)
        self.assertTrue(s["checks"]["advance"])
        self.assertEqual((s["effects"][0]["fixed"], s["effects"][0]["broken"]), (8192, 8192))
        h["M"][0, 0] = False
        checks = report.summarize(x, h, g)["checks"]
        self.assertFalse(checks["hits"] or checks["advance"])
        self.assertTrue(checks["specific"])

    def test_unrounded_thresholds_and_strict_simultaneous_lower_limits(self):
        for i, minimum in enumerate((.010, .010, .005)):
            rows = deepcopy(self.result["effects"])
            key = "specific" if i == 2 else "advance"
            rows[i]["mean"] = minimum
            self.assertTrue(report._checks(rows)[key])
            rows[i]["mean"] = float(np.nextafter(minimum, 0.))
            self.assertFalse(report._checks(rows)[key])
            rows[i]["mean"] = minimum
            rows[i]["simultaneous"][0] = 0.
            self.assertFalse(report._checks(rows)[key])
            rows[i]["simultaneous"][0] = 1e-12
            self.assertTrue(report._checks(rows)[key])
            rows[i]["descriptive"] = True
            self.assertFalse(report._checks(rows)[key])

    def test_constants_and_empty_groups(self):
        x, h, g = _generated()
        for p in PATHS:
            x[p][:] = 3. if p == "M" else 3.25
        x["A"][1::4] += .125
        g[:] = 1
        s = report.summarize(x, h, g)
        self.assertTrue(all(r["descriptive"] for r in s["effects"]))
        self.assertIsNone(s["critical"])
        self.assertFalse(s["checks"]["advance"] or s["checks"]["specific"])
        self.assertIn("†", report.render(s))
        for r in s["effects"][9:]:
            self.assertEqual((r["targets"], r["ties"], r["mean"]), (0, 64, 0.))
        g[::5, :2], g[2::7, 10:13] = 2, 3
        s = report.summarize(x, h, g)
        self.assertIsNotNone(s["critical"])
        self.assertTrue(all(r["descriptive"] for r in s["effects"][:9]))
        self.assertFalse(any(r["descriptive"] for r in s["effects"][9:]))
        self.assertFalse(s["checks"]["advance"] or s["checks"]["specific"])

    def test_one_target_in_each_mask_with_opposite_effects(self):
        x, h, g = _generated()
        g[:] = 0
        g[5, 3], g[63, 1] = 2, 3
        x["S"] = x["M"].copy()
        x["S"][5, 3] += 1.
        x["S"][63, 1] -= 1.
        h["S"][5, 3], h["M"][5, 3] = False, True
        h["S"][63, 1], h["M"][63, 1] = True, False
        s = report.summarize(x, h, g)
        for r, domain, sign in zip(s["effects"][9:], ("Chinese", "QA"), (1, -1), strict=True):
            self.assertEqual((r["targets"], r["ties"]), (1, 63))
            self.assertEqual((r["wins"] - r["losses"], r["fixed"] - r["broken"]), (sign, sign))
            self.assertAlmostEqual(r["mean"], sign / 16384, places=16)
            self.assertAlmostEqual(r["domains"][domain], sign / 4096, places=16)
            for d in DOMAINS:
                if d != domain:
                    self.assertEqual((r["domains"][d], r["by_domain"][d]["ties"]), (0., 16))

    def test_invalid_inputs(self):
        x, h, g = _generated()
        self.assertEqual(self.result, report.summarize(x, h, g.astype(np.int16)))
        for bad in (g.astype(bool), g.astype(float), g[:-1], np.ma.array(g),
                    g.astype(np.int16)-1, g.astype(np.uint16)+256, g+1):
            with self.assertRaises(ValueError):
                report.summarize(x, h, bad)
        for src, bad in ((x, x["M"].astype(np.float32)), (h, h["M"].astype(int)),
                         (h, h["M"][:-1]), (h, np.ma.array(h["M"])), (x, -x["M"]),
                         (x, np.full_like(x["M"], np.nan)), (x, np.full_like(x["M"], np.inf))):
            old, src["M"] = src["M"], bad
            with self.assertRaises(ValueError):
                report.summarize(x, h, g)
            src["M"] = old
        with self.assertRaises(ValueError):
            report.summarize(dict(x, extra=x["S"]), h, g)
        del h["X"]
        with self.assertRaises(ValueError):
            report.summarize(x, h, g)

    def test_tampering(self):
        for change in (
            lambda s: s.update(draws=10000),
            lambda s: s.update(token_ids=[]),
            lambda s: s["losses"][3].update(correct=1),
            lambda s: s["effects"].reverse(),
            lambda s: s["effects"][1].pop("pointwise"),
            lambda s: s["effects"][2].update(sd=float("nan")),
            lambda s: s["effects"][3].update(pointwise=[1., -1.]),
            lambda s: s["effects"][4].update(simultaneous=[-.002, .002]),
            lambda s: s["effects"][5]["groups"]["inside"].update(contribution=0.),
            lambda s: s["effects"][6]["by_domain"]["math"]["groups"]["far"].update(fixed=None),
            lambda s: s["effects"][6]["by_domain"]["math"].update(wins=9),
            lambda s: s["effects"][7].update(right="S"),
            lambda s: s["effects"][8].update(left="X"),
            lambda s: s["effects"][9].update(group="unseen"),
            lambda s: s["effects"][10].update(group="far"),
            lambda s: s["effects"][9].update(targets=16384),
            lambda s: s["effects"][10].update(denominator=256),
            lambda s: s["effects"][9]["by_domain"]["QA"].update(fixed=0),
            lambda s: s["effects"][10].update(broken=0),
            lambda s: s["checks"].update(advance=1),
            lambda s: s["checks"].update(advance=False),
            lambda s: s["checks"].update(specific=False),
        ):
            invalid = deepcopy(self.result)
            change(invalid)
            with self.assertRaises(ValueError):
                report.validate(invalid)

    def test_group_transitions_must_reconcile_through_each_student(self):
        # Preserve the pooled, domain and pair totals but move one correction
        # between groups on only one leg of S to A to M.
        invalid = deepcopy(self.result)
        r = invalid["effects"][3]
        for piece in (r, r["by_domain"]["English"]):
            piece["groups"]["inside"]["fixed"] += 1
            piece["groups"]["boundary"]["fixed"] -= 1
        with self.assertRaisesRegex(ValueError, "grouped hit transitions"):
            report.render(invalid)


if __name__ == "__main__":
    unittest.main()
