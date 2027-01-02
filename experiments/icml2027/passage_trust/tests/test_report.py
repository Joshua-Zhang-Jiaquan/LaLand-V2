"""Independent checks of paired guarded reads on generated histories."""

from copy import deepcopy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from passage_read import report as base
from passage_trust import report
from vote_state import stats, wire

PANELS = {"ordinary": (30, ("english", "chinese", "math", "qa")),
          "packed": (10, ("english", "chinese"))}
NAMES = ("guard", "safe", "rotate", "donor", "recent", "exchange", "native",
         "flat", "read", "plain", "all", "prefix", "prior")
PAIRS = tuple((name, "guard") for name in NAMES[1:])
PASS = dict(association=True, distance=True, retain=True, advance=True, shield=True, budget=True)


def _generated(panel):
    n, domains = PANELS[panel]
    rng = np.random.default_rng(2405)
    offsets = dict(safe=.003, rotate=.004, donor=.005, recent=.016, exchange=.007,
                   native=.02, flat=-.0006, read=-.001, plain=.001, all=.002,
                   prefix=.0001, prior=-.0001)
    records = []
    for i in range(len(domains)):
        for j in range(n):
            score = 2. + i/4 + j/64
            for direction in (1, -1):
                # Opposite signs within each reciprocal pair make counts and
                # intervals sensitive to using the wrong resampling unit.
                row = {p: score + v + direction/8 + i*.00005 + rng.uniform(-.0006, .0006)
                       for p, v in offsets.items()}
                records.append(dict(row, guard=score))
    return records


def _independent(panel, rows):
    n, groups = PANELS[panel]
    values = {k: np.array([r[k] for r in rows]) for k in NAMES}
    changes = np.stack([values[k] - values["guard"] for k in NAMES[1:]])
    paired = (changes[:, ::2] + changes[:, 1::2]) / 2
    # Gather sampled pairs directly in independent domain blocks.
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.zeros((12, 10000))
    for i in range(len(groups)):
        ids = rng.integers(i*n, (i+1)*n, size=(10000, n))
        for j, row in enumerate(paired):
            draws[j] += row[ids].mean(axis=1) / len(groups)
    mean, sd = paired.mean(axis=1), draws.std(axis=1, ddof=1)
    maximum = (np.abs(draws - mean[:, None]) / sd[:, None]).max(axis=0)
    critical = np.percentile(maximum, 97.5, method="linear")
    bands = mean[:, None] + [-1., 1.] * (critical * sd[:, None])
    pointwise = np.percentile(draws, [2.5, 97.5], axis=1, method="linear").T
    return values, paired, sd, critical, bands, pointwise


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = {p: _generated(p) for p in PANELS}
        cls.outputs = {p: report.summarize(p, rows) for p, rows in cls.inputs.items()}

    def test_every_level_interval_and_trim_on_both_panels(self):
        self.assertEqual((report.LEVELS, report.DIFFS), (NAMES, PAIRS))
        for panel, (n, groups) in PANELS.items():
            s = self.outputs[panel]
            vals, pairs, sd, critical, joint, point = _independent(panel, self.inputs[panel])
            self.assertEqual(set(s), {"levels", "effects", "decisions", "resample_error", "critical"})
            self.assertEqual(tuple(s["effects"]), NAMES[1:])
            self.assertEqual(s["decisions"], PASS)
            self.assertLess(s["resample_error"], 1.e-12)
            self.assertAlmostEqual(s["critical"], critical, places=11)
            for name in NAMES:
                level = s["levels"][name]
                self.assertEqual(wire(level), wire(stats._level(vals[name], groups)))
                self.assertAlmostEqual(level["mean"], vals[name].mean(), places=13)
                for i, group in enumerate(groups):
                    mean = vals[name][2*n*i:2*n*(i+1)].mean()
                    self.assertAlmostEqual(level["by_domain"][group], mean, places=13)
            for j, name in enumerate(NAMES[1:]):
                e, v = s["effects"][name], pairs[j]
                self.assertAlmostEqual(e["mean"], v.mean(), places=13)
                self.assertAlmostEqual(e["scale"], sd[j], places=13)
                assert_allclose(e["pointwise"], point[j], rtol=0., atol=1.e-13)
                assert_allclose(e["band"], joint[j], rtol=0., atol=1.e-13)
                for i, group in enumerate(groups):
                    self.assertAlmostEqual(e["by_domain"][group], v[i*n:(i+1)*n].mean(), places=13)
                good, bad = int((v > 1.e-12).sum()), int((v < -1.e-12).sum())
                self.assertEqual((e["better"], e["worse"], e["ties"]),
                                 (good, bad, len(v) - good - bad))
                self.assertEqual(e["removed"], min(3, good))
                retained = sorted(v, reverse=True)[min(3, good):]
                self.assertAlmostEqual(e["trimmed"], sum(retained) / len(retained), places=13)

    def test_unrounded_boundaries_and_diagnostic_independence(self):
        source = self.outputs["packed"]["effects"]
        for gate, names in (("association", ("safe", "rotate", "donor")),
                            ("distance", ("recent", "exchange")), ("retain", ("flat", "read")),
                            ("shield", ("plain",)), ("budget", ("all",))):
            limit = -.002 if gate == "retain" else 0.
            expected = {**PASS, gate: False, "advance": gate in ("shield", "budget")}
            for name in names:
                for field in ("band", "trimmed", "scale"):
                    e = deepcopy(source)
                    boundary = 0. if field == "scale" else limit
                    above = float(np.nextafter(boundary, 1.))
                    for value, result in ((boundary, expected), (above, PASS)):
                        e[name][field] = [value, .01] if field == "band" else value
                        self.assertEqual(report.decisions(e), result)
        e = deepcopy(source)
        e["safe"]["mean"] = .002
        self.assertEqual(report.decisions(e), PASS)
        e["safe"]["mean"] = float(np.nextafter(.002, 0.))
        self.assertEqual(report.decisions(e), dict(PASS, association=False, advance=False))

    def test_retention_depends_on_both_joint_lower_limits(self):
        for name in ("flat", "read"):
            rows = _generated("packed")
            for i, row in enumerate(rows):
                row[name] = row["guard"] - .0019 + (.001 if i % 4 < 2 else -.001)
            s = report.summarize("packed", rows)
            effect = s["effects"][name]
            self.assertGreater(effect["mean"], -.002)
            self.assertGreater(effect["trimmed"], -.002)
            self.assertLess(effect["band"][0], -.002)
            self.assertEqual(s["decisions"], dict(PASS, retain=False, advance=False))

    def test_constant_effects_and_optional_comparisons(self):
        rows = _generated("packed")
        for row in rows:
            for name in ("plain", "all", "native", "prior", "prefix"):
                row[name] = row["guard"] + .125
        s = report.summarize("packed", rows)
        self.assertEqual(s["decisions"], dict(PASS, shield=False, budget=False))
        self.assertIn("plain − guard †", report.render("packed", s))
        for row in rows:
            row["flat"] = row["guard"]
        s = report.summarize("packed", rows)
        self.assertEqual(s["decisions"],
                         dict(PASS, retain=False, advance=False, shield=False, budget=False))
        for i, row in enumerate(rows):
            row.update(dict.fromkeys(NAMES, 0.))
            row["safe"] = 1. if i < 20 else 2.
            row["donor"] = 1.e-12
        s = report.summarize("packed", rows)
        self.assertEqual(s["critical"], 0.)
        self.assertEqual(s["decisions"], dict.fromkeys(PASS, False))
        self.assertEqual(s["effects"]["safe"]["band"], [1.5, 1.5])
        self.assertEqual(s["effects"]["donor"]["ties"], 20)
        for row in rows[:4]:
            row["donor"] = 1.
        donor = report.summarize("packed", rows)["effects"]["donor"]
        self.assertEqual((donor["better"], donor["ties"], donor["removed"]), (2, 18, 2))
        self.assertAlmostEqual(donor["trimmed"], 1.e-12, places=23)

    def test_rendered_tables_round_trip_and_frozen_report_unchanged(self):
        for panel, s in self.outputs.items():
            public = json.loads(json.dumps(s, allow_nan=False, sort_keys=True))
            self.assertIs(report.validate(panel, public), public)
            text = report.render(panel, public)
            self.assertEqual(text, report.render(panel, s))
            self.assertTrue(text.endswith("\n"))
            order = [text.index(a + " − guard") for a in NAMES[1:]]
            self.assertEqual(order, sorted(order))
            for key in ("10,000", "PCG64 seed 42", "97.5%", "Pointwise 95%", "Trimmed gain",
                        "−0.002", "log 2", "diagnostic only", "41 predictions",
                        "120 reciprocal" if panel == "ordinary" else "20 reciprocal"):
                self.assertIn(key, text)
            for key in PASS:
                self.assertIn(f"| {key.title()} |", text)
            for name, level in s["levels"].items():
                columns = [level["mean"], *level["by_domain"].values()]
                self.assertIn(f"| {name} | " + " | ".join(f"{v:.7f}" for v in columns), text)
            for name, e in s["effects"].items():
                lo, hi = e["band"]
                self.assertIn(f'| {name} − guard | {e["mean"]:+.7f} | [{lo:+.7f}, {hi:+.7f}]', text)
                self.assertIn(f'| {e["removed"]} | {e["trimmed"]:+.7f} |', text)
        earlier = [{k: r[k] for k in base.LEVELS} for r in self.inputs["packed"]]
        old = base.summarize("packed", earlier)
        self.assertEqual(len(old["effects"]), 7)
        self.assertIn("weighting", old["decisions"])
        self.assertNotIn("guard", old["levels"])
        for name in base.LEVELS:
            self.assertEqual(wire(old["levels"][name]), wire(self.outputs["packed"]["levels"][name]))

    def test_invalid_panels_and_values(self):
        rows = _generated("packed")
        for panel, bad in (("other", rows), ("ordinary", rows), ("packed", self.inputs["ordinary"]),
                           ("packed", rows[:-1]), ("packed", tuple(rows))):
            with self.assertRaises(ValueError):
                report.summarize(panel, bad)
        for value in ([], np.array(1.), True, np.bool_(True), 1j, "0.5", None, -.01, np.inf, np.nan):
            rows[-1]["guard"] = value
            with self.assertRaises(ValueError):
                report.summarize("packed", rows)
        del rows[-1]["guard"]
        with self.assertRaises(ValueError):
            report.summarize("packed", rows)
        rows[-1].update(guard=1., extra=2.)
        with self.assertRaises(ValueError):
            report.summarize("packed", rows)

    def test_aggregate_tampering(self):
        for change in (
            lambda s: s.update(records=[]),
            lambda s: s.update(critical=0.),
            lambda s: s.update(resample_error=1.e-12),
            lambda s: s["effects"].pop("prior"),
            lambda s: s["levels"]["guard"].update(mean=float("inf")),
            lambda s: s["levels"]["rotate"]["by_domain"].update(math=1.),
            lambda s: s["effects"]["donor"].update(scale=True),
            lambda s: s["effects"]["plain"].update(band=[0., 1.]),
            lambda s: s["effects"]["all"].update(pointwise=[1., 0.]),
            lambda s: s["effects"]["safe"].update(pointwise=[0., 1.]),
            lambda s: s["effects"]["recent"].update(trimmed=2.),
            lambda s: s["effects"]["exchange"].update(removed=0),
            lambda s: s["effects"]["safe"].update(ties=999),
            lambda s: s["effects"]["prefix"].update(better=False),
            lambda s: s["effects"]["flat"].update(mean=.012),
            lambda s: s["decisions"].update(retain=1),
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
        with self.assertRaises(ValueError):
            report.validate("ordinary", self.outputs["packed"])


if __name__ == "__main__":
    unittest.main()
