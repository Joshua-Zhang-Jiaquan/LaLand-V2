"""Generated histories for the prompt code comparisons and decisions."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from prompt_codes import report

PATHS = ("GL", "GS", "GR", "P1", "PS", "B", "PF", "PR", "A")
PAIRS = (("GL", "PS"), ("GS", "PS"), ("P1", "PS"), ("B", "PS"), ("PS", "PF"),
         ("PF", "PR"), ("A", "PR"), ("GL", "PR"), ("GR", "PR"))
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")


def _generated():
    rng = np.random.default_rng(4726)
    shape = (64, 256)
    base = rng.uniform(2., 4., shape)
    offsets = dict(GL=.021, GS=-.011, GR=-.010, P1=.0012, PS=0.,
                   B=.009, PF=-.001, PR=-.005, A=-.002)
    loss = {p: base + v + rng.uniform(-.001, .001, (64, 1)) + rng.uniform(-.01, .01, shape)
            for p, v in offsets.items()}
    hit = {p: rng.random(shape) < .45 for p in PATHS}
    # Many corrections and regressions, exactly tied total.
    hit["PS"] = np.roll(hit["GL"], shift=1, axis=1)
    groups = rng.integers(4, size=shape, dtype=np.uint8)
    groups[::7] = 0
    groups[3::4] = 2
    return loss, hit, groups


def _reference(docs):
    # Count the sampled histories per draw and use weighted sums, independent
    # of width_trial's direct gather of the nine document contrasts.
    rng = np.random.Generator(np.random.PCG64(177313))
    samples = np.empty((20000, 9))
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

    def test_nine_effects_against_independent_resamples(self):
        self.assertEqual((report.PATHS, report.PAIRS), (PATHS, PAIRS))
        loss, hit, groups = self.data
        docs = np.array([(loss[a] - loss[b]).mean(axis=1) for a, b in PAIRS])
        sd, critical, pointwise, joint = _reference(docs)
        s = self.result
        self.assertEqual((s["documents"], s["targets"], s["draws"], s["seed"]), (64, 16384, 20000, 177313))
        self.assertEqual((len(s["effects"]), s["interactions"]), (9, []))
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
                      "Corrections / regressions", "Query refinement", "3,840", "−0.020", "0.002",
                      "Contributions to mean loss reduction"):
            self.assertIn(token, table)
        for r in s["effects"]:
            for group in r["groups"].values():
                self.assertIn(f'{group["contribution"]:+.6f}', table)
            for d in DOMAINS:
                c = r["by_domain"][d]
                self.assertIn(f'{r["domains"][d]:+.8g} · {c["fixed"]:,} / {c["broken"]:,}', table)

    def test_strict_simultaneous_lower_limits_and_constants(self):
        checks = self.result["checks"]
        self.assertEqual(checks, dict(lexical=True, retention=True, hits=True, primary=True,
                                      history=True, alignment=True, refinement=True))
        for i, key in ((0, "lexical"), (1, "retention"), (2, "history"), (3, "alignment"),
                       (5, "refinement"), (6, "refinement")):
            lower = -.020 if i == 1 else 0.
            rows = deepcopy(self.result["effects"])
            rows[i]["simultaneous"][0] = float(np.nextafter(lower, 1.))
            self.assertEqual(report._checks(rows), checks)
            expected = {**checks, key: False, "primary": i > 1}
            rows[i]["simultaneous"][0] = lower
            self.assertEqual(report._checks(rows), expected)
            rows[i]["simultaneous"][0] = .001
            rows[i]["descriptive"] = True
            self.assertEqual(report._checks(rows), expected)
        rows = deepcopy(self.result["effects"])
        for i in (4, 7, 8):
            rows[i]["descriptive"] = True
        self.assertEqual(report._checks(rows), checks)

    def test_inclusive_mean_requirements_apply_only_to_registered_rows(self):
        for i, key, minimum in ((0, "lexical", .010), (3, "alignment", .005),
                                (5, "refinement", .002), (6, "refinement", .002)):
            rows = deepcopy(self.result["effects"])
            rows[i]["mean"] = minimum
            self.assertTrue(report._checks(rows)[key])
            rows[i]["mean"] = float(np.nextafter(minimum, 0.))
            self.assertFalse(report._checks(rows)[key])
            self.assertEqual(report._checks(rows)["primary"], i != 0)

    def test_retention_allows_some_loss_but_uses_the_joint_lower_limit(self):
        self.assertLess(self.result["effects"][1]["mean"], 0.)
        self.assertTrue(self.result["checks"]["retention"])
        x, h, g = _generated()
        x["GS"] = x["PS"] - .01995 + np.repeat([-.004, .004], 32)[:, None]
        s = report.summarize(x, h, g)
        self.assertGreater(s["effects"][1]["mean"], -.020)
        self.assertLess(s["effects"][1]["simultaneous"][0], -.020)
        self.assertEqual(s["checks"], {**self.result["checks"], "retention": False, "primary": False})

    def test_one_lost_hit_blocks_primary_even_with_all_loss_checks_met(self):
        baseline = self.result["effects"][0]
        self.assertGreater(baseline["fixed"], 1000)
        self.assertEqual(baseline["fixed"], baseline["broken"])
        x, h, g = _generated()
        h["PS"].flat[np.flatnonzero(h["PS"])[0]] = False
        s = report.summarize(x, h, g)
        self.assertEqual(s["checks"], {**self.result["checks"], "hits": False, "primary": False})

    def test_no_rescues_and_both_refinement_controls_required(self):
        for a, b, key in (("GL", "PS", "lexical"), ("P1", "PS", "history"),
                          ("B", "PS", "alignment"), ("PF", "PR", "refinement"),
                          ("A", "PR", "refinement")):
            x, h, g = _generated()
            x[a] = x[b].copy()
            s = report.summarize(x, h, g)
            self.assertEqual(s["checks"], {**self.result["checks"], key: False,
                                           "primary": key != "lexical"})

    def test_regrouping_has_no_effect_on_the_paired_family(self):
        x, h, g = self.data
        s = report.summarize(x, h, np.roll(g, 7, axis=1))
        for k in ("losses", "critical", "checks"):
            self.assertEqual(s[k], self.result[k])
        for a, b in zip(s["effects"], self.result["effects"], strict=True):
            for k in ("mean", "pointwise", "simultaneous", "domains", "fixed", "broken"):
                self.assertEqual(a[k], b[k])
            self.assertNotEqual(a["groups"], b["groups"])

    def test_history_and_alignment_keep_their_own_thresholds(self):
        x, h, g = _generated()
        self.assertEqual(report.summarize(dict(reversed(x.items())), dict(reversed(h.items())), g),
                         self.result)
        for values in (x, h):
            values["P1"], values["B"] = values["B"], values["P1"]
        s = report.summarize(x, h, g)
        self.assertEqual(s["critical"], self.result["critical"])
        self.assertEqual(s["checks"], {**self.result["checks"], "alignment": False})
        for i, j in ((2, 3), (3, 2)):
            self.assertEqual(s["effects"][i], {**self.result["effects"][j], "left": PAIRS[i][0]})

    def test_domain_constants_cannot_clear_any_interval_check(self):
        x, h, g = _generated()
        for p in PATHS:
            x[p][:] = 3. if p == "PS" else 3.25
        x["GL"][1::4] += .125
        x["PR"][:] = 2.75
        g[:] = 1
        s = report.summarize(x, h, g)
        self.assertIsNone(s["critical"])
        self.assertEqual([k for k, passed in s["checks"].items() if passed], ["hits"])
        self.assertIn("†", report.render(s))
        self.assertIn("—", report.render(s))

    def test_invalid_arrays(self):
        x, h, g = _generated()
        self.assertEqual(report.summarize(x, h, g.astype(np.int16)), self.result)
        for bad in (g.astype(bool), g.astype(float), g[:-1], np.ma.array(g),
                    g.astype(np.int16)-1, g.astype(np.uint16)+256):
            with self.assertRaises(ValueError):
                report.summarize(x, h, bad)
        for src, bad in ((x, x["GL"].astype(np.float32)), (h, h["GL"].astype(int)), (h, h["GL"][:-1]),
                         (h, np.ma.array(h["GL"])), (x, -x["GL"]), (x, np.full_like(x["GL"], np.nan))):
            old, src["GL"] = src["GL"], bad
            with self.assertRaises(ValueError):
                report.summarize(x, h, g)
            src["GL"] = old
        with self.assertRaises(ValueError):
            report.summarize(dict(x, extra=x["GL"]), h, g)
        del h["PS"]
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
            lambda s: s["checks"].update(retention=False),
            lambda s: s["checks"].update(lexical=1),
            lambda s: s["checks"].update(alignment=False),
            lambda s: s["checks"].update(primary=False),
            lambda s: s["checks"].update(history=False),
            lambda s: s["checks"].update(refinement=False),
            lambda s: s["checks"].update(hits=False),
            lambda s: s["checks"].update(extra=True),
            lambda s: s["losses"].reverse(),
            lambda s: s["effects"][5].update(left="A"),
            lambda s: s["effects"][8].update(right="PS"),
        ):
            invalid = deepcopy(self.result)
            change(invalid)
            with self.assertRaises(ValueError):
                report.render(invalid)

    def test_changes_hidden_by_correct_pooled_and_domain_totals(self):
        # GL to PR must agree with the three-step route via PS and PF.
        for i in (0, 4, 5, 7):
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

    def test_four_flips_per_target_are_valid_but_one_is_impossible(self):
        x, h, g = _generated()
        h["PS"] = ~h["GL"]
        h["PF"] = h["GL"]
        h["PR"] = h["PS"]
        report.summarize(x, h, g)

        # Preserve net gains, overall and per-domain totals. Two inside
        # targets would change only in the direct GL to PR comparison.
        g[:, :128], g[:, 128:] = 0, 1
        h["PS"] = h["PF"] = h["GL"]
        h["PR"] = h["GL"].copy()
        h["PR"][:, 128:] = ~h["PR"][:, 128:]
        invalid = report.summarize(x, h, g)
        row = invalid["effects"][7]
        for piece in (row, row["by_domain"]["English"]):
            for key in ("fixed", "broken"):
                piece["groups"]["inside"][key] += 1
                piece["groups"]["boundary"][key] -= 1
        with self.assertRaisesRegex(ValueError, "grouped hit transitions"):
            report.validate(invalid)

    def test_last_bit_of_unrounded_limit(self):
        invalid = deepcopy(self.result)
        band = invalid["effects"][2]["simultaneous"]
        band[1] = float(np.nextafter(band[1], 0.))
        with self.assertRaisesRegex(ValueError, "simultaneous limit"):
            report.validate(invalid)

    def test_controls_cannot_imply_conflicting_ps_hits_in_one_group(self):
        x, h, g = _generated()
        g[:, :128], g[:, 128:] = 0, 1
        h["GS"][:] = False
        h["P1"][:] = True
        h["PS"] = g == 0
        invalid = report.summarize(x, h, g)
        # GS to PS already requires every inside target to be a PS hit.
        # Move a P1 to PS regression there, preserving row and domain totals.
        row = invalid["effects"][2]
        for piece in (row, row["by_domain"]["English"]):
            piece["groups"]["inside"]["broken"] += 1
            piece["groups"]["boundary"]["broken"] -= 1
        with self.assertRaisesRegex(ValueError, "grouped PS hit counts"):
            report.validate(invalid)


if __name__ == "__main__":
    unittest.main()
