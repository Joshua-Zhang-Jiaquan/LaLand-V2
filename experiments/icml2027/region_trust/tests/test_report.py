"""Generated reciprocal histories and independent checks of both panels."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from region_trust import report
from vote_state import stats, wire

PANELS = {"ordinary": (30, ("english", "chinese", "math", "qa")),
          "packed": (10, ("english", "chinese"))}
NAMES = ("region", "stripe", "pooled", "keep", "return", "half", "safe", "recent",
         "native", "exchange_region", "exchange_pooled")
PAIRS = (("pooled", "region"), ("stripe", "region"), ("safe", "region"),
         ("half", "region"), ("return", "region"), ("keep", "region"),
         ("recent", "region"), ("exchange_region", "region"), ("native", "region"),
         ("exchange_pooled", "exchange_region"))


def _generated(panel):
    n, domains = PANELS[panel]
    rng = np.random.default_rng(3094)
    records = []
    offsets = dict(region=0., stripe=.011, pooled=.009, keep=.002, **{"return": -.005},
                   half=.001, safe=-.001, recent=.017, native=.075,
                   exchange_region=.023, exchange_pooled=.012)
    for i in range(len(domains)):
        for j in range(n):
            base = 2. + i/4 + j/64
            for direction in (1, -1):
                # The two directions often have opposite signs. Only their
                # average should enter the pair counts and bootstrap.
                r = {p: base + v + direction/8 + i*.001 + rng.uniform(-.006, .006)
                     for p, v in offsets.items()}
                r["region"] = base
                records.append(r)
    return records


def _independent(panel, records):
    n, domains = PANELS[panel]
    values = {p: np.array([r[p] for r in records]) for p in NAMES}
    changes = np.array([values[a] - values[b] for a, b in PAIRS])
    paired = (changes[:, ::2] + changes[:, 1::2]) / 2
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.zeros((10, 10000))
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
            self.assertEqual(s["decisions"], dict(location=True, distance=True))
            self.assertEqual(tuple(s["effects"]), tuple(a for a, _ in PAIRS))
            self.assertLess(s["resample_error"], 1.e-12)
            self.assertAlmostEqual(s["critical"], critical, places=11)
            for name in NAMES:
                r = s["levels"][name]
                original = stats._level(np.array([rec[name] for rec in self.inputs[panel]]), groups)
                self.assertEqual(wire(r), wire(original))
                self.assertAlmostEqual(r["mean"], vals[name].mean(), places=13)
                for i, group in enumerate(groups):
                    self.assertAlmostEqual(r["by_domain"][group], vals[name][2*n*i:2*n*(i+1)].mean(), places=13)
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
            self.assertLess(s["effects"]["exchange_pooled"]["mean"], 0.)
            self.assertGreater(s["levels"]["exchange_pooled"]["mean"], s["levels"]["region"]["mean"])

    def test_round_trip_order_and_original_vote_state_unchanged(self):
        for panel, s in self.outputs.items():
            public = json.loads(json.dumps(s, allow_nan=False, sort_keys=True))
            self.assertIs(report.validate(panel, public), public)
            text = report.render(panel, public)
            self.assertEqual(text, report.render(panel, s))
            order = [text.index(a + " − " + b) for a, b in PAIRS]
            self.assertEqual(order, sorted(order))
            for key in ("10,000", "PCG64 seed 42", "97.5%", "Trimmed gain", "Pointwise 95%",
                        "Location", "Distance", "120 reciprocal" if panel == "ordinary" else "20 reciprocal"):
                self.assertIn(key, text)
        old = stats.contrasts("packed", np.zeros((40, 10)))
        self.assertEqual(old["decisions"], dict(trust=False, history=False))
        self.assertIn("exchange_keep", old["effects"])
        self.assertNotIn("exchange_pooled", old["effects"])

    def test_thresholds_and_sensitivity_are_separate(self):
        source = self.outputs["packed"]["effects"]
        for name in ("pooled", "stripe", "recent", "exchange_region"):
            location = name in ("pooled", "stripe")
            for key, value in (("scale", 0.), ("band", [0., .1]), ("trimmed", 0.)):
                effects = deepcopy(source)
                effects[name][key] = value
                self.assertEqual(report.decisions(effects),
                                 dict(location=not location or key == "trimmed", distance=location))
        effects = deepcopy(source)
        effects["pooled"]["mean"] = .002
        self.assertTrue(report.decisions(effects)["location"])
        effects["pooled"]["mean"] = float(np.nextafter(.002, 0.))
        self.assertEqual(report.decisions(effects), dict(location=False, distance=True))

    def test_independent_failures_with_generated_cohorts(self):
        for name in ("pooled", "stripe", "recent", "exchange_region"):
            records = _generated("packed")
            for r in records:
                r[name] = r["region"] + .125
            s = report.summarize("packed", records)
            self.assertEqual(s["effects"][name]["scale"], 0.)
            self.assertEqual(s["decisions"],
                             dict(location=name in ("recent", "exchange_region"),
                                  distance=name in ("pooled", "stripe")))

    def test_domain_constants_and_sign_tolerance(self):
        records = [dict.fromkeys(NAMES, 0.) for _ in range(40)]
        for i, r in enumerate(records):
            r["pooled"] = 1. if i < 20 else 2.
            r["recent"] = 1e-12
        s = report.summarize("packed", records)
        self.assertEqual(s["critical"], 0.)
        self.assertEqual(s["decisions"], dict(location=False, distance=False))
        self.assertEqual(s["effects"]["pooled"]["band"], [1.5, 1.5])
        self.assertEqual(s["effects"]["recent"]["ties"], 20)
        self.assertIn("†", report.render("packed", s))
        for r in records[:4]:
            r["recent"] = 1.
        s = report.summarize("packed", records)
        recent = s["effects"]["recent"]
        self.assertEqual((recent["better"], recent["ties"], recent["removed"]), (2, 18, 2))
        self.assertAlmostEqual(recent["trimmed"], 1.e-12, places=23)

    def test_bad_inputs(self):
        records = _generated("packed")
        for panel, bad in (("other", records), ("ordinary", records), ("packed", records[:-1]),
                           ("packed", tuple(records))):
            with self.assertRaises(ValueError):
                report.summarize(panel, bad)
        for value in ([], np.array(1.), True, np.bool_(True), 1j, "0.5", None, -.01, np.inf, np.nan):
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
            lambda s: s.update(resample_error=1e-12),
            lambda s: s["effects"].pop("exchange_pooled"),
            lambda s: s["levels"]["region"].update(mean=float("inf")),
            lambda s: s["levels"]["stripe"]["by_domain"].update(math=1.),
            lambda s: s["effects"]["pooled"].update(scale=True),
            lambda s: s["effects"]["stripe"].update(band=[0., 1.]),
            lambda s: s["effects"]["keep"].update(pointwise=[1., 0.]),
            lambda s: s["effects"]["recent"].update(trimmed=2.),
            lambda s: s["effects"]["recent"].update(trimmed=0.),
            lambda s: s["effects"]["exchange_region"].update(removed=0),
            lambda s: s["effects"]["safe"].update(ties=999),
            lambda s: s["effects"]["native"].update(better=False),
            lambda s: s["effects"]["exchange_pooled"].update(mean=.012),
            lambda s: s["decisions"].update(location=1),
            lambda s: s["decisions"].update(distance=False),
            lambda s: s["decisions"].update(extra=True),
        ):
            invalid = deepcopy(self.outputs["packed"])
            change(invalid)
            with self.assertRaises(ValueError):
                report.render("packed", invalid)
        with self.assertRaises(ValueError):
            report.validate("ordinary", self.outputs["packed"])


if __name__ == "__main__":
    unittest.main()
