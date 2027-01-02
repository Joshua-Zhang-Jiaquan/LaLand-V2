"""Generated reciprocal histories and independent checks of the seven effects."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from passage_read import report
from vote_state import stats, wire

PANELS = {"ordinary": (30, ("english", "chinese", "math", "qa")),
          "packed": (10, ("english", "chinese"))}
NAMES = ("read", "safe", "rotate", "donor", "recent", "exchange", "native", "flat")
PAIRS = tuple((k, "read") for k in NAMES[1:])
PASS = dict(association=True, distance=True, weighting=True, advance=True)


def _generated(panel):
    n, domains = PANELS[panel]
    rng = np.random.default_rng(3094)
    records = []
    offsets = dict(safe=.009, rotate=.011, donor=.007, recent=.017, exchange=.023,
                   native=-.015, flat=.004)
    for i in range(len(domains)):
        for j in range(n):
            base = 2. + i/4 + j/64
            for direction in (1, -1):
                # Opposite signs in each pair test the unit of inference.
                r = {p: base + v + direction/8 + i*.001 + rng.uniform(-.006, .006)
                     for p, v in offsets.items()}
                records.append(dict(r, read=base))
    return records


def _independent(panel, records):
    n, domains = PANELS[panel]
    values = {p: np.array([r[p] for r in records]) for p in NAMES}
    changes = np.array([values[a] - values[b] for a, b in PAIRS])
    paired = (changes[:, ::2] + changes[:, 1::2]) / 2
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.zeros((7, 10000))
    for i in range(len(domains)):
        ids = rng.integers(i * n, (i+1) * n, size=(10000, n))
        for j, row in enumerate(paired):
            draws[j] += row[ids].mean(axis=1) / len(domains)
    sd = draws.std(axis=1, ddof=1)
    means = paired.mean(axis=1)
    z = np.abs(draws - means[:, None]) / sd[:, None]
    critical = np.percentile(z.max(axis=0), 97.5, method="linear")
    bands = means[:, None] + [-1., 1.] * (critical * sd[:, None])
    point = np.percentile(draws, [2.5, 97.5], axis=1, method="linear").T
    return values, paired, sd, critical, bands, point


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = {p: _generated(p) for p in PANELS}
        cls.outputs = {p: report.summarize(p, r) for p, r in cls.inputs.items()}

    def test_every_contrast_and_interval_on_both_panels(self):
        self.assertEqual(report.LEVELS, NAMES)
        self.assertEqual(report.DIFFS, PAIRS)
        for panel, (n, groups) in PANELS.items():
            s = self.outputs[panel]
            vals, rows, sd, critical, joint, point = _independent(panel, self.inputs[panel])
            self.assertEqual(set(s), {"levels", "effects", "decisions", "resample_error", "critical"})
            self.assertEqual(s["decisions"], PASS)
            self.assertEqual(tuple(s["effects"]), NAMES[1:])
            self.assertLess(s["resample_error"], 1.e-12)
            self.assertAlmostEqual(s["critical"], critical, places=11)
            for name in NAMES:
                r = s["levels"][name]
                self.assertEqual(wire(r), wire(stats._level(vals[name], groups)))
                self.assertAlmostEqual(r["mean"], vals[name].mean(), places=13)
                for i, group in enumerate(groups):
                    mean = vals[name][2*n*i:2*n*(i+1)].mean()
                    self.assertAlmostEqual(r["by_domain"][group], mean, places=13)
            for j, (name, _) in enumerate(PAIRS):
                e, values = s["effects"][name], rows[j]
                self.assertAlmostEqual(e["mean"], values.mean(), places=13)
                self.assertAlmostEqual(e["scale"], sd[j], places=13)
                assert_allclose(e["pointwise"], point[j], rtol=0., atol=1.e-13)
                assert_allclose(e["band"], joint[j], rtol=0., atol=1.e-13)
                for i, group in enumerate(groups):
                    self.assertAlmostEqual(e["by_domain"][group], values[i*n:(i+1)*n].mean(), places=13)
                good = int((values > 1.e-12).sum())
                bad = int((values < -1.e-12).sum())
                self.assertEqual((e["better"], e["worse"], e["ties"]),
                                 (good, bad, n*len(groups) - good - bad))
                self.assertEqual(e["removed"], min(3, good))
                retained = sorted(values, reverse=True)[min(3, good):]
                self.assertAlmostEqual(e["trimmed"], sum(retained) / len(retained), places=13)
            self.assertLess(s["effects"]["native"]["mean"], 0.)

    def test_round_trip_render_and_original_draws_unchanged(self):
        for panel, s in self.outputs.items():
            public = json.loads(json.dumps(s, allow_nan=False, sort_keys=True))
            self.assertIs(report.validate(panel, public), public)
            text = report.render(panel, public)
            self.assertEqual(text, report.render(panel, s))
            self.assertTrue(text.endswith("\n"))
            order = [text.index(a + " − " + b) for a, b in PAIRS]
            self.assertEqual(order, sorted(order))
            for key in ("10,000", "PCG64 seed 42", "97.5%", "Trimmed gain", "Pointwise 95%",
                        "Association", "Distance", "Weighting", "Advance", "diagnostic only",
                        "120 reciprocal" if panel == "ordinary" else "20 reciprocal"):
                self.assertIn(key, text)
            for name in NAMES:
                level = s["levels"][name]
                columns = [level["mean"], *level["by_domain"].values()]
                self.assertIn(f"| {name} | " + " | ".join(f"{v:.7f}" for v in columns), text)
            for name, e in s["effects"].items():
                lo, hi = e["band"]
                self.assertIn(f'| {name} − read | {e["mean"]:+.7f} | [{lo:+.7f}, {hi:+.7f}]', text)
                self.assertIn(f'| {e["removed"]} | {e["trimmed"]:+.7f} |', text)
        old = stats.contrasts("packed", np.zeros((40, 10)))
        self.assertEqual(old["decisions"], dict(trust=False, history=False))
        self.assertEqual(len(old["effects"]), 10)

    def test_exact_thresholds_and_independent_weighting(self):
        source = self.outputs["packed"]["effects"]
        for name in NAMES[1:]:
            association = name not in ("safe", "rotate", "donor")
            distance = name not in ("recent", "exchange")
            for key, value in (("scale", 0.), ("band", [0., .1]), ("trimmed", 0.)):
                effects = deepcopy(source)
                effects[name][key] = value
                self.assertEqual(report.decisions(effects),
                                 dict(association=association, distance=distance,
                                      weighting=name != "flat", advance=association and distance))
        effects = deepcopy(source)
        effects["safe"]["mean"] = .002
        self.assertEqual(report.decisions(effects), PASS)
        effects["safe"]["mean"] = float(np.nextafter(.002, 0.))
        self.assertEqual(report.decisions(effects), dict(PASS, association=False, advance=False))

    def test_small_safe_gain_blocks_advance_despite_positive_limits(self):
        records = _generated("packed")
        for i, r in enumerate(records):
            r["safe"] = r["read"] + .001 + (i % 4) * .0001
        s = report.summarize("packed", records)
        self.assertGreater(s["effects"]["safe"]["band"][0], 0.)
        self.assertGreater(s["effects"]["safe"]["trimmed"], 0.)
        self.assertLess(s["effects"]["safe"]["mean"], .002)
        self.assertEqual(s["decisions"], dict(PASS, association=False, advance=False))

    def test_constants_cannot_pass_and_weighting_cannot_veto_or_rescue(self):
        for name in NAMES[1:]:
            records = _generated("packed")
            for r in records:
                r[name] = r["read"] + .125
            s = report.summarize("packed", records)
            self.assertEqual(s["effects"][name]["scale"], 0.)
            self.assertEqual(s["decisions"],
                             dict(association=name not in ("safe", "rotate", "donor"),
                                  distance=name not in ("recent", "exchange"),
                                  weighting=name != "flat", advance=name in ("flat", "native")))
            self.assertIn(name + " − read †", report.render("packed", s))

    def test_domain_constants_sign_tolerance_and_few_positive_pairs(self):
        records = [dict.fromkeys(NAMES, 0.) for _ in range(40)]
        for i, r in enumerate(records):
            r["safe"] = 1. if i < 20 else 2.
            r["recent"] = 1.e-12
        s = report.summarize("packed", records)
        self.assertEqual(s["critical"], 0.)
        self.assertEqual(s["decisions"], dict.fromkeys(PASS, False))
        self.assertEqual(s["effects"]["safe"]["band"], [1.5, 1.5])
        self.assertEqual(s["effects"]["recent"]["ties"], 20)
        for r in records[:4]:
            r["recent"] = 1.
        recent = report.summarize("packed", records)["effects"]["recent"]
        self.assertEqual((recent["better"], recent["ties"], recent["removed"]), (2, 18, 2))
        self.assertAlmostEqual(recent["trimmed"], 1.e-12, places=23)

    def test_bad_inputs_and_outside_panels(self):
        records = _generated("packed")
        for panel, bad in (("other", records), (None, records), ([], records),
                           ("ordinary", records), ("packed", self.inputs["ordinary"]),
                           ("packed", records[:-1]), ("packed", tuple(records))):
            with self.assertRaises(ValueError):
                report.summarize(panel, bad)
        for panel in ("other", "ordinary", None, []):
            with self.assertRaises(ValueError):
                report.validate(panel, self.outputs["packed"])
        for value in ([], np.array(1.), True, np.bool_(True), np.timedelta64(1, "s"),
                      1j, "0.5", None, -.01, np.inf, np.nan):
            records[-1]["native"] = value
            with self.assertRaises(ValueError):
                report.summarize("packed", records)
        del records[-1]["native"]
        with self.assertRaises(ValueError):
            report.summarize("packed", records)
        records[-1].update(native=1., extra=2.)
        with self.assertRaises(ValueError):
            report.summarize("packed", records)

    def test_aggregate_tampering(self):
        for change in (
            lambda s: s.update(records=[]),
            lambda s: s.update(critical=0.),
            lambda s: s.update(resample_error=1.e-12),
            lambda s: s["effects"].pop("native"),
            lambda s: s["levels"]["read"].update(mean=float("inf")),
            lambda s: s["levels"]["rotate"]["by_domain"].update(math=1.),
            lambda s: s["effects"]["donor"].update(scale=True),
            lambda s: s["effects"]["rotate"].update(band=[0., 1.]),
            lambda s: s["effects"]["flat"].update(pointwise=[1., 0.]),
            lambda s: s["effects"]["safe"].update(pointwise=[0., 1.]),
            lambda s: s["effects"]["recent"].update(trimmed=2.),
            lambda s: s["effects"]["recent"].update(trimmed=0.),
            lambda s: s["effects"]["exchange"].update(removed=0),
            lambda s: s["effects"]["safe"].update(ties=999),
            lambda s: s["effects"]["native"].update(better=False),
            lambda s: s["effects"]["flat"].update(mean=.012),
            lambda s: s["decisions"].update(association=1),
            lambda s: s["decisions"].update(extra=True),
        ):
            invalid = deepcopy(self.outputs["packed"])
            change(invalid)
            with self.assertRaises(ValueError):
                report.render("packed", invalid)
        for name in PASS:
            invalid = deepcopy(self.outputs["packed"])
            invalid["decisions"][name] = False
            with self.assertRaises(ValueError):
                report.validate("packed", invalid)


if __name__ == "__main__":
    unittest.main()
