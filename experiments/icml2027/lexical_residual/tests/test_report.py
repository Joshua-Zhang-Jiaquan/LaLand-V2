"""Synthetic lexical residuals on rotating-domain histories."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from lexical_residual import report
from prompt_codes import report as prompt

PATHS = ("GL", "GS", "PS", "C", "B", "A", "F")
PAIRS = (("GL", "A"), ("C", "A"), ("B", "A"), ("F", "A"),
         ("GS", "A"), ("PS", "A"), ("GL", "C"), ("GL", "B"))
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")
PASS = dict(lexical=True, content=True, alignment=True, retention=True, advance=True, excluded=False)


def _generated():
    rng = np.random.default_rng(4752)
    shape = (64, 256)
    base = rng.uniform(2., 4., shape)
    offsets = dict(GL=.021, GS=-.011, PS=-.002, C=.007, B=.009, A=0., F=.001)
    loss = {p: base + v + rng.uniform(-.001, .001, (64, 1)) + rng.uniform(-.01, .01, shape)
            for p, v in offsets.items()}
    hit = {p: rng.random(shape) < .45 for p in PATHS}
    hit["A"] = np.roll(hit["GL"], 1, axis=1)  # same total with both types of change
    groups = rng.integers(4, size=shape, dtype=np.uint8)
    groups[3::4] = 2
    return loss, hit, groups


def _reference(docs):
    # Use sampled history counts for an independent weighted reduction.
    rng = np.random.Generator(np.random.PCG64(177313))
    draws = np.empty((20000, 8))
    for start in range(0, len(draws), 500):
        ids = 4 * rng.integers(16, size=(500, 4, 16)) + np.arange(4)[:, None]
        bins = ids + 64 * np.arange(500)[:, None, None]
        counts = np.bincount(bins.ravel(), minlength=500*64).reshape(500, 64)
        draws[start:start+500] = counts @ docs.T / 64
    means, sd = docs.mean(axis=1), draws.std(axis=0, ddof=1)
    z = (np.abs(draws - means) / sd).max(axis=1)
    critical = np.percentile(z, 95)
    return (sd, critical, np.percentile(draws, [2.5, 97.5], axis=0).T,
            means[:, None] + critical * sd[:, None] * [-1, 1])


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _generated()
        cls.result = report.summarize(*cls.data)

    def test_shared_draws_and_eight_contrasts(self):
        s = self.result
        self.assertEqual((report.PATHS, report.PAIRS), (PATHS, PAIRS))
        self.assertEqual((len(prompt.PATHS), len(prompt.PAIRS), prompt.PAIRS[0]), (9, 9, ("GL", "PS")))
        self.assertEqual((s["documents"], s["targets"], s["draws"], s["seed"]),
                         (64, 16384, 20000, 177313))
        self.assertEqual(s["interactions"], [])
        self.assertEqual(s["checks"], PASS)
        loss, hit, groups = self.data
        docs = np.array([(loss[a] - loss[b]).mean(axis=1) for a, b in PAIRS])
        sd, critical, point, joint = _reference(docs)
        self.assertAlmostEqual(s["critical"], critical, places=11)
        for i, ((a, b), r) in enumerate(zip(PAIRS, s["effects"], strict=True)):
            self.assertEqual((r["left"], r["right"]), (a, b))
            self.assertAlmostEqual(r["sd"], sd[i], places=14)
            assert_allclose(r["pointwise"], point[i], rtol=0., atol=1.e-14)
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
                    select = groups[ix] == j
                    g = c["groups"][name]
                    v = (loss[a][ix] - loss[b][ix])[select]
                    self.assertEqual((g["targets"], g["fixed"], g["broken"]),
                                     (v.size, up[select].sum(), down[select].sum()))
                    self.assertAlmostEqual(g["contribution"], v.sum() / select.size, places=14)
                    if v.size:
                        self.assertAlmostEqual(g["gain"], v.mean(), places=14)
                    else:
                        self.assertIsNone(g["gain"])

    def test_absolute_levels_and_tables_after_json_round_trip(self):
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
                self.assertIn(f'{r["domains"][d]:.9f} · {r["by_domain"][d]:,}', table)
        for token in ("20,000", "11,778", "16,384", "0.010", "0.005", "PCG64 seed 177313",
                      "Corrections / regressions", "Target excluded", "3,840", "−0.020",
                      "Contributions to mean loss reduction"):
            self.assertIn(token, table)
        for (a, b), r in zip(PAIRS, s["effects"], strict=True):
            self.assertIn(f"{a} − {b}", table)
            for g in r["groups"].values():
                self.assertIn(f'{g["contribution"]:+.6f}', table)
            for d in DOMAINS:
                c = r["by_domain"][d]
                self.assertIn(f'{r["domains"][d]:+.8g} · {c["fixed"]:,} / {c["broken"]:,}', table)

    def test_strict_bounds_and_inclusive_means(self):
        for i, gate in enumerate(("lexical", "content", "alignment", "alignment", "retention")):
            rows = deepcopy(self.result["effects"])
            fail = {**PASS, gate: False, "advance": False}
            lower = -.020 if i == 4 else 0.
            rows[i]["simultaneous"][0] = lower
            self.assertEqual(report._checks(rows), fail)
            rows[i]["simultaneous"][0] = float(np.nextafter(lower, 1.))
            self.assertEqual(report._checks(rows), PASS)
            rows[i]["descriptive"] = True
            self.assertEqual(report._checks(rows), fail)
            if i < 3:
                rows[i]["descriptive"] = False
                rows[i]["mean"] = minimum = .010 if i == 0 else .005
                self.assertEqual(report._checks(rows), PASS)
                rows[i]["mean"] = float(np.nextafter(minimum, 0.))
                self.assertEqual(report._checks(rows), fail)
        rows = deepcopy(self.result["effects"])
        for r in rows[5:]:
            r["descriptive"] = True
        self.assertEqual(report._checks(rows), PASS)

    def test_exclusion_uses_first_upper_bound_and_never_a_constant(self):
        x, h, g = _generated()
        x["GL"] -= .015
        s = report.summarize(x, h, g)
        self.assertEqual(s["checks"], dict(PASS, lexical=False, advance=False, excluded=True))
        rows = s["effects"]
        rows[0]["simultaneous"][1] = .010
        self.assertFalse(report._checks(rows)["excluded"])
        rows[0]["simultaneous"][1] = float(np.nextafter(.010, 0.))
        self.assertTrue(report._checks(rows)["excluded"])
        rows[0]["descriptive"] = True
        self.assertFalse(report._checks(rows)["excluded"])

    def test_no_rescue_for_lost_hit_rotated_readout_or_retention(self):
        x, h, g = _generated()
        h["A"].flat[np.flatnonzero(h["A"])[0]] = False
        self.assertEqual(report.summarize(x, h, g)["checks"], dict(PASS, lexical=False, advance=False))
        x, h, g = _generated()
        x["F"] = x["A"].copy()
        self.assertEqual(report.summarize(x, h, g)["checks"], dict(PASS, alignment=False, advance=False))
        x, h, g = _generated()
        x["GS"] = x["A"] - .01995 + np.repeat([-.004, .004], 32)[:, None]
        s = report.summarize(x, h, g)
        self.assertGreater(s["effects"][4]["mean"], -.020)
        self.assertLess(s["effects"][4]["simultaneous"][0], -.020)
        self.assertEqual(s["checks"], dict(PASS, retention=False, advance=False))

    def test_domain_constants_empty_groups_and_reversed_keys(self):
        x, h, g = _generated()
        self.assertEqual(report.summarize(dict(reversed(x.items())), h, g.astype(np.int16)), self.result)
        for p in PATHS:
            x[p][:] = 3. if p in ("A", "GL") else 3.25
        x["C"][1::4] += .125
        g[:] = 1
        s = report.summarize(x, h, g)
        self.assertIsNone(s["critical"])
        self.assertEqual(s["checks"], dict.fromkeys(PASS, False))
        self.assertIn("†", report.render(s))
        self.assertIn("—", report.render(s))

    def test_invalid_inputs(self):
        x, h, g = self.data
        for bad in (g.astype(bool), g[:-1], np.ma.array(g),
                    g.astype(np.int16)-1, g.astype(np.uint16)+256):
            with self.assertRaises(ValueError):
                report.summarize(x, h, bad)
        for bad in (x["GL"].astype(np.float32), -x["GL"], np.full_like(x["GL"], np.nan)):
            with self.assertRaises(ValueError):
                report.summarize(dict(x, GL=bad), h, g)
        for bad in (h["A"].astype(int), h["A"][:-1], np.ma.array(h["A"])):
            with self.assertRaises(ValueError):
                report.summarize(x, dict(h, A=bad), g)
        with self.assertRaises(ValueError):
            report.summarize(dict(x, extra=x["GL"]), h, g)

    def test_changed_limits_order_counts_and_gates(self):
        for change in (
            lambda s: s.update(draws=10000),
            lambda s: s["effects"].reverse(),
            lambda s: s["losses"][2].update(correct=1),
            lambda s: s["effects"][0].update(sd=float("inf")),
            lambda s: s["effects"][1].update(pointwise=[1., -1.]),
            lambda s: s["effects"][3]["by_domain"]["English"].update(fixed=0),
            lambda s: s["effects"][4]["groups"]["inside"].update(contribution=0.),
            lambda s: s["checks"].update(lexical=1),
            lambda s: s["checks"].update(extra=True),
        ):
            invalid = deepcopy(self.result)
            change(invalid)
            with self.assertRaises(ValueError):
                report.render(invalid)
        for gate in PASS:
            invalid = deepcopy(self.result)
            invalid["checks"][gate] = not PASS[gate]
            with self.assertRaises(ValueError):
                report.validate(invalid)
        invalid = deepcopy(self.result)
        band = invalid["effects"][0]["simultaneous"]
        band[1] = float(np.nextafter(band[1], 0.))
        with self.assertRaisesRegex(ValueError, "simultaneous limit"):
            report.validate(invalid)

    def test_both_two_step_paths_reconcile_with_the_direct_path(self):
        # Keep pooled and English totals intact while shifting changes between groups.
        for index in (0, 1, 2, 6, 7):
            for kind in ("loss", "hits"):
                invalid = deepcopy(self.result)
                row = invalid["effects"][index]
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

    def test_impossible_flips_with_unchanged_net_hit_counts(self):
        x, h, g = _generated()
        g[:, :128], g[:, 128:] = 0, 1
        h["C"] = h["B"] = h["GL"]
        h["A"] = h["GL"].copy()
        h["A"][:, 128:] = ~h["A"][:, 128:]
        invalid = report.summarize(x, h, g)
        # The direct path shows two inside changes but neither step via C
        # or B changes any inside predictions. Net hit counts still match.
        row = invalid["effects"][0]
        for piece in (row, row["by_domain"]["English"]):
            for key in ("fixed", "broken"):
                piece["groups"]["inside"][key] += 1
                piece["groups"]["boundary"][key] -= 1
        with self.assertRaisesRegex(ValueError, "grouped hit transitions"):
            report.validate(invalid)

    def test_reversible_changes_and_incompatible_hit_bounds(self):
        x, h, g = _generated()
        g[:, :128], g[:, 128:] = 0, 1
        h["A"] = h["GL"] = g == 0
        h["C"] = h["B"] = ~h["A"]
        h["GS"][:] = False
        h["PS"][:] = True
        invalid = report.summarize(x, h, g)
        # GS to A requires every inside target correct. Move one PS to A
        # regression inside without changing either reader's domain totals.
        row = invalid["effects"][5]
        for piece in (row, row["by_domain"]["English"]):
            piece["groups"]["inside"]["broken"] += 1
            piece["groups"]["boundary"]["broken"] -= 1
        with self.assertRaisesRegex(ValueError, "grouped A hit counts"):
            report.validate(invalid)


if __name__ == "__main__":
    unittest.main()
