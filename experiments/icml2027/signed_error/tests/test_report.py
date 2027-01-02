"""Generated histories for signed error contrasts and their decision rules."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from signed_error import report

PATHS = ("E", "D", "L", "W", "Y", "P", "M", "A")
PAIRS = (("E", "M"), ("D", "M"), ("L", "M"), ("W", "M"), ("Y", "M"), ("P", "M"),
         ("A", "M"), ("E", "L"), ("E", "W"), ("E", "Y"), ("E", "D"))
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")


def _generated():
    rng = np.random.default_rng(4123)
    shape = (64, 256)
    base = rng.uniform(2., 4., shape)
    offsets = dict(E=.032, D=.021, L=.015, W=.008, Y=.004, P=.006, M=0., A=.002)
    loss = {p: base + v + rng.uniform(-.002, .002, (64, 1)) + rng.uniform(-.01, .01, shape)
            for p, v in offsets.items()}
    hit = {p: rng.random(shape) < .45 for p in PATHS}
    # Many corrections and regressions, exactly tied total.
    hit["M"] = np.roll(hit["E"], shift=1, axis=1)
    groups = rng.integers(4, size=shape, dtype=np.uint8)
    groups[::7] = 0
    groups[3::4] = 2
    return loss, hit, groups


def _reference(docs):
    # Count the sampled histories per draw and use weighted sums, independent
    # of width_trial's direct gather of the eleven document contrasts.
    rng = np.random.Generator(np.random.PCG64(177313))
    samples = np.empty((20000, 11))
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

    def test_eleven_effects_against_independent_resamples(self):
        self.assertEqual((report.PATHS, report.PAIRS), (PATHS, PAIRS))
        loss, hit, groups = self.data
        docs = np.array([(loss[a] - loss[b]).mean(axis=1) for a, b in PAIRS])
        sd, critical, pointwise, joint = _reference(docs)
        s = self.result
        self.assertEqual((s["documents"], s["targets"], s["draws"], s["seed"]), (64, 16384, 20000, 177313))
        self.assertEqual((len(s["effects"]), s["interactions"]), (11, []))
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
        for token in ("20,000", "11,778", "16,384", "0.010", "0.005", "PCG64 seed 177313",
                      "Corrections / regressions", "Below target", "Contributions to mean loss reduction"):
            self.assertIn(token, table)
        for r in s["effects"]:
            for group in r["groups"].values():
                self.assertIn(f'{group["contribution"]:+.6f}', table)
            for d in DOMAINS:
                c = r["by_domain"][d]
                self.assertIn(f'{r["domains"][d]:+.8g} · {c["fixed"]:,} / {c["broken"]:,}', table)

    def test_all_seven_lower_limits_and_constants(self):
        s = self.result
        self.assertEqual(s["checks"], dict(practical=True, signed=True, pairing=True,
                                           advance=True, below_target=False))
        for i, key in enumerate(("practical",) * 3 + ("signed",) * 2 + ("pairing",) * 2):
            for field, value in (("descriptive", True), ("simultaneous", [0., .02])):
                rows = deepcopy(s["effects"])
                rows[i][field] = value
                self.assertEqual(report._checks(rows), {**s["checks"], key: False, "advance": False})
        rows = deepcopy(s["effects"])
        for row in rows[7:]:
            row["descriptive"] = True
        self.assertEqual(report._checks(rows), s["checks"])

    def test_unrounded_mean_and_upper_limit_boundaries(self):
        for i, minimum in ((0, .010), (1, .010), (2, .010), (5, .005)):
            rows = deepcopy(self.result["effects"])
            rows[i]["mean"] = minimum
            self.assertTrue(report._checks(rows)["advance"])
            rows[i]["mean"] = float(np.nextafter(minimum, 0.))
            self.assertFalse(report._checks(rows)["advance"])
        rows = deepcopy(self.result["effects"])
        rows[2].update(mean=.009, simultaneous=[.008, .010])
        self.assertFalse(report._checks(rows)["below_target"])
        rows[2]["simultaneous"][1] = float(np.nextafter(.010, 0.))
        self.assertTrue(report._checks(rows)["below_target"])
        rows[2]["descriptive"] = True
        self.assertFalse(report._checks(rows)["below_target"])

    def test_below_target_and_unresolved_are_distinct(self):
        x, h, g = _generated()
        x["L"] = x["M"] + .006 + np.arange(64)[:, None] / 1.e5
        s = report.summarize(x, h, g)
        self.assertEqual(s["checks"], dict(practical=False, signed=True, pairing=True,
                                           advance=False, below_target=True))
        x["L"] = x["M"] + .00995 + np.repeat([-.004, .004], 32)[:, None]
        s = report.summarize(x, h, g)
        self.assertLess(s["effects"][2]["mean"], .010)
        self.assertGreater(s["effects"][2]["simultaneous"][1], .010)
        self.assertFalse(s["checks"]["advance"] or s["checks"]["below_target"])

    def test_one_lost_hit_blocks_advancement(self):
        baseline = self.result["effects"][0]
        self.assertGreater(baseline["fixed"], 1000)
        self.assertEqual(baseline["fixed"], baseline["broken"])
        x, h, g = _generated()
        h["M"].flat[np.flatnonzero(h["M"])[0]] = False
        s = report.summarize(x, h, g)
        self.assertEqual(s["checks"], {**self.result["checks"], "practical": False, "advance": False})

    def test_signed_components_and_shifted_comparison_cannot_substitute(self):
        for p in ("W", "Y", "A"):
            x, h, g = _generated()
            x[p] = x["M"].copy()
            if p != "A":
                x[p] -= np.arange(64)[:, None] / 1.e4
            s = report.summarize(x, h, g)
            key = "pairing" if p == "A" else "signed"
            self.assertEqual(s["checks"], {**self.result["checks"], key: False, "advance": False})

    def test_regrouping_has_no_effect_on_the_paired_family(self):
        x, h, g = self.data
        s = report.summarize(x, h, np.roll(g, 7, axis=1))
        for k in ("losses", "critical", "checks"):
            self.assertEqual(s[k], self.result[k])
        for a, b in zip(s["effects"], self.result["effects"], strict=True):
            for k in ("mean", "pointwise", "simultaneous", "domains", "fixed", "broken"):
                self.assertEqual(a[k], b[k])
            self.assertNotEqual(a["groups"], b["groups"])

    def test_reader_permutations_preserve_family_but_keep_row_six_threshold_on_P(self):
        x, h, g = _generated()
        self.assertEqual(report.summarize(dict(reversed(x.items())), dict(reversed(h.items())), g),
                         self.result)
        for values in (x, h):
            values["P"], values["A"] = values["A"], values["P"]
        s = report.summarize(x, h, g)
        self.assertEqual(s["critical"], self.result["critical"])
        self.assertEqual(s["checks"], {**self.result["checks"], "pairing": False, "advance": False})
        for i, j in ((5, 6), (6, 5)):
            expected = {**self.result["effects"][j], "left": PAIRS[i][0]}
            self.assertEqual(s["effects"][i], expected)

    def test_domain_constants_cannot_clear_any_interval_check(self):
        x, h, g = _generated()
        for p in PATHS:
            x[p][:] = 3. if p == "M" else 3.25
        x["E"][1::4] += .125
        x["L"][:] = 3.
        g[:] = 1
        s = report.summarize(x, h, g)
        self.assertIsNone(s["critical"])
        self.assertFalse(any(s["checks"].values()))
        self.assertIn("†", report.render(s))
        self.assertIn("—", report.render(s))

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
        del h["M"]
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
            lambda s: s["effects"][2].update(simultaneous=[0., .010]),
            lambda s: s["effects"][3]["by_domain"]["English"].update(fixed=0),
            lambda s: s["effects"][4]["groups"]["inside"].update(contribution=0.),
            lambda s: s["effects"][4]["groups"]["inside"].update(targets=None),
            lambda s: s["checks"].update(signed=False),
            lambda s: s["checks"].update(practical=1),
            lambda s: s["checks"].update(pairing=False),
            lambda s: s["checks"].update(advance=False),
            lambda s: s["checks"].update(below_target=True),
            lambda s: s["checks"].update(extra=True),
            lambda s: s["losses"].reverse(),
            lambda s: s["effects"][5].update(left="A"),
            lambda s: s["effects"][10].update(right="L"),
        ):
            invalid = deepcopy(self.result)
            change(invalid)
            with self.assertRaises(ValueError):
                report.render(invalid)

    def test_changes_hidden_by_correct_pooled_and_domain_totals(self):
        # Each two-step route from E to M must reproduce the direct group
        # contributions and net top-one changes, even after domains are pooled.
        for i in range(7, 11):
            for kind in ("loss", "hits"):
                invalid = deepcopy(self.result)
                row = invalid["effects"][i]
                for piece, n in ((row, 16384), (row["by_domain"]["English"], 4096)):
                    for name, sign in (("inside", 1), ("boundary", -1)):
                        g = piece["groups"][name]
                        if kind == "hits":
                            g["fixed"] += sign
                        else:
                            g["contribution"] += sign * .125 / n
                            g["gain"] += sign * .125 / g["targets"]
                with self.assertRaisesRegex(ValueError, "aggregate gain|grouped hit transitions"):
                    report.validate(invalid)

    def test_last_bit_of_unrounded_limit(self):
        invalid = deepcopy(self.result)
        band = invalid["effects"][2]["simultaneous"]
        band[1] = float(np.nextafter(band[1], 0.))
        with self.assertRaisesRegex(ValueError, "simultaneous limit"):
            report.validate(invalid)


if __name__ == "__main__":
    unittest.main()
