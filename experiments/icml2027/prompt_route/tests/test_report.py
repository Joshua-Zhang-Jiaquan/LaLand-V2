"""Independent conditional bootstrap and gate checks on generated losses."""

from copy import deepcopy
import json
from math import nextafter
from unittest import TestCase

import numpy as np

from interrupted import report as earlier
from prompt_route import report as r

NAMES = ("prompt", "recent", "removed", "exchange", "rotate", "wrong", "flat",
         "selected", "fixed", "posterior", "global", "alone", "native")
DOMAINS = ("english", "chinese", "math", "qa")
PASS = dict(distance=True, binding=True, retention=True, advance=True, weighting=True, update=True)


def fixture():
    rng = np.random.default_rng(731)
    labels = tuple(int(k) for _ in DOMAINS for k in rng.permutation([0, 1] * 15))
    flags = tuple(i % (4 if k else 9) == 0 for i, k in enumerate(labels))
    x = np.empty((240, 13))
    offsets = np.array([30, 9, 12, 17, 21, 10, 7, 15, -7, 11, 0, -5])
    for i, split in enumerate(labels):
        # Opposite changes within a pair expose any accidental row resampling.
        # The posterior is better on average but within the retention margin.
        x[2*i:2*i+2, 0] = 2. + i/512 + split/8
        noise = rng.integers(-64, 65, size=(2, 12))
        x[2*i:2*i+2, 1:] = (x[2*i, 0] + np.array([[.25], [-.25]]) + offsets/2048
                            + (noise + 3*split)/32768)
    x.setflags(write=False)
    return x, labels, flags


def oracle(pairs):
    # Gather sampled pairs directly with disjoint index ranges per domain.
    rng = np.random.Generator(np.random.PCG64(42))
    draws = np.zeros((12, 10000))
    for first in range(0, 60, 15):
        idx = rng.integers(first, first + 15, (10000, 15))
        for row, v in zip(draws, pairs.T, strict=True):
            row += v[idx].mean(1) / 4.
    mu = pairs.mean(0)
    sd = draws.std(1, ddof=1)
    scores = np.abs(draws.T - mu) / sd
    critical = np.percentile(scores.max(1), 97.5, method="linear")
    pointwise = np.percentile(draws, [2.5, 97.5], axis=1, method="linear").T
    joint = np.column_stack((mu - critical*sd, mu + critical*sd))
    return sd, critical, pointwise, joint


class PromptRouteReport(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.labels, cls.flags = fixture()
        cls.s = r.summarize(cls.x, cls.labels, cls.flags)

    def test_independent_replay_both_splits_and_pooled(self):
        self.assertEqual(r.LEVELS, NAMES)
        self.assertEqual(r.DIFFS, tuple((k, "prompt") for k in NAMES[1:]))
        self.assertEqual(self.s["decisions"], PASS)
        self.assertNotEqual(*[p["flagged"] for p in self.s["splits"]])
        for i, part in enumerate([*self.s["splits"], self.s]):
            ids = np.array([k for k, split in enumerate(self.labels) if i == split or i == 2])
            levels = (self.x[2*ids] + self.x[2*ids + 1]) / 2
            pairs = levels[:, 1:] - levels[:, :1]
            keep = ~np.asarray(self.flags)[ids]
            self.assertEqual(part["flagged"], len(ids) - sum(keep))
            for key, v in zip(NAMES, levels.T, strict=True):
                domains = dict(zip(DOMAINS, (b.mean() for b in np.split(v, 4)), strict=True))
                self.assertEqual(part["levels"][key], dict(mean=v.mean(), by_domain=domains))
            if i < 2:
                sd, cv, marginal, joint = oracle(pairs)
                self.assertEqual(part["split"], i)
                self.assertAlmostEqual(part["critical"], cv, places=11)
                self.assertLess(part["resample_error"], 1.e-12)
            else:
                self.assertEqual(set(part), {"levels", "effects", "splits", "flagged", "decisions"})
            for j, (key, v) in enumerate(zip(NAMES[1:], pairs.T, strict=True)):
                e = part["effects"][key]
                self.assertEqual(e["mean"], v.mean())
                self.assertEqual(e["unflagged"], v[keep].mean())
                for d, block in zip(DOMAINS, np.split(v, 4), strict=True):
                    self.assertEqual(e["by_domain"][d], block.mean())
                wins, losses = sum(v > 1.e-12), sum(v < -1.e-12)
                self.assertEqual((e["better"], e["worse"], e["ties"]),
                                 (wins, losses, len(v) - wins - losses))
                if i == 2:
                    self.assertEqual(set(e), {"mean", "by_domain", "unflagged",
                                              "better", "worse", "ties"})
                    continue
                cut = min(wins, 3)
                self.assertEqual(e["removed"], cut)
                self.assertEqual(e["trimmed"], np.mean(sorted(v, reverse=True)[cut:]))
                self.assertAlmostEqual(e["scale"], sd[j], places=13)
                np.testing.assert_allclose(e["pointwise"], marginal[j], atol=1.e-13, rtol=0)
                np.testing.assert_allclose(e["band"], joint[j], atol=1.e-13, rtol=0)

    def test_strict_boundaries_for_all_checks(self):
        failures = {
            "recent": ("distance", "binding", "advance"),
            "removed": ("distance", "binding", "advance"),
            "exchange": ("distance", "binding", "advance"),
            "rotate": ("binding", "advance"), "wrong": ("binding", "advance"),
            "posterior": ("retention", "advance"), "global": ("advance",),
            "flat": ("weighting",), "selected": ("update",), "fixed": ("update",),
            "alone": (), "native": (),
        }
        for i in (0, 1):
            for key, blocked in failures.items():
                for field in ("scale", "band", "trimmed"):
                    parts = deepcopy(self.s["splits"])
                    e = parts[i]["effects"][key]
                    floor = -.005 if key == "posterior" and field != "scale" else 0.
                    failed = dict(PASS, **dict.fromkeys(blocked, False))
                    for value, expected in ((floor, failed), (nextafter(floor, 1.), PASS)):
                        e[field] = [value, 1.] if field == "band" else value
                        self.assertEqual(r.decisions(parts), expected, (i, key, field))

    def test_retention_requires_both_splits(self):
        for i in (0, 1):
            e = self.s["splits"][i]["effects"]["posterior"]
            self.assertLess(e["band"][1], 0.)
            self.assertGreater(e["band"][0], -.005)
        x = self.x.copy()
        x[np.repeat(np.array(self.labels) == 1, 2), 9] -= .0023
        s = r.summarize(x, self.labels, self.flags)
        self.assertGreater(s["effects"]["posterior"]["mean"], -.005)
        self.assertLess(s["splits"][1]["effects"]["posterior"]["band"][1], -.005)
        self.assertEqual(s["decisions"], dict(PASS, retention=False, advance=False))

    def test_constants_and_independent_diagnostics(self):
        x = self.x.copy()
        x[:, [6, 8]] = x[:, :1]
        s = r.summarize(x, self.labels, self.flags)
        self.assertEqual(s["decisions"], dict(PASS, weighting=False, update=False))
        self.assertIn("fixed − prompt †", r.render(s))
        x[:, 9] = x[:, 0] + 1./256
        s = r.summarize(x, self.labels, self.flags)
        self.assertFalse(s["decisions"]["retention"])
        for part in s["splits"]:
            self.assertEqual(part["effects"]["posterior"]["scale"], 0.)
        x[:, 1:] = x[:, :1]
        s = r.summarize(x, self.labels, self.flags)
        self.assertEqual(s["decisions"], dict.fromkeys(PASS, False))
        self.assertEqual(s["splits"][0]["critical"], 0.)

    def test_shared_reader_levels_and_isolated_bindings(self):
        shared = ("posterior", "recent", "global", "alone", "native")
        self.assertEqual(len(earlier.LEVELS), 10)
        self.assertEqual(earlier.LEVELS[0], "posterior")
        x = np.random.default_rng(77).uniform(1., 6., self.x.shape)
        old_x = np.column_stack([x[:, NAMES.index(k)] if k in shared else x[:, 0]
                                 for k in earlier.LEVELS])
        old = earlier.summarize(old_x, self.labels, self.flags)
        current = r.summarize(x, self.labels, self.flags)
        self.assertEqual(earlier.summarize(old_x, self.labels, self.flags), old)
        for a, b in zip([old, *old["splits"]], [current, *current["splits"]], strict=True):
            for key in shared:
                self.assertEqual(a["levels"][key], b["levels"][key])
            for key in shared[1:]:
                shift = b["effects"][key]["mean"] - b["effects"]["posterior"]["mean"]
                self.assertAlmostEqual(a["effects"][key]["mean"], shift, places=13)
        with self.assertRaises(ValueError):
            r.validate(old)
        with self.assertRaises(ValueError):
            earlier.validate(current)

    def test_overlap_sensitivity_is_separate(self):
        for flags in ((False,)*120, (True,)*120, tuple(k == 0 for k in self.labels)):
            s = r.summarize(self.x, self.labels, flags)
            self.assertEqual(s["decisions"], PASS)
            for part in s["splits"]:
                for e in part["effects"].values():
                    self.assertEqual(e["unflagged"], None if part["flagged"] else e["mean"])
            for key, e in s["effects"].items():
                expected = None if all(flags) else (e["mean"] if not any(flags)
                                                    else s["splits"][1]["effects"][key]["mean"])
                self.assertEqual(e["unflagged"], expected)
            if any(flags):
                self.assertIn("—", r.render(s))

    def test_reject_wrong_shapes_types_and_strata(self):
        for x in (self.x[:, :10], self.x[:-1], self.x.T, np.ma.array(self.x),
                  self.x.astype(np.float32), self.x.tolist()):
            with self.assertRaises(ValueError):
                r.summarize(x, self.labels, self.flags)
        for value in (-1., np.inf, np.nan):
            x = self.x.copy()
            x[-1, -1] = value
            with self.assertRaises(ValueError):
                r.summarize(x, self.labels, self.flags)
        for labels in (self.labels[:-1], list(self.labels), (0,)*60 + (1,)*60,
                       (False, 1)*60, (np.int64(0), 1)*60, (2, 0)*60):
            with self.assertRaises(ValueError):
                r.summarize(self.x, labels, self.flags)
        for flags in (list(self.flags), self.flags[1:], (np.bool_(True),)*120, (1,)*120):
            with self.assertRaises(ValueError):
                r.summarize(self.x, self.labels, flags)

    def test_reject_modified_decisions_and_inconsistent_reports(self):
        p = ("splits", 0)
        e = p + ("effects", "posterior")
        lower = self.s["splits"][0]["effects"]["posterior"]["band"][0]
        for path, value in (
            *((("decisions", k), False) for k in PASS),
            (("decisions", "binding"), 1), (("decisions", "mechanism"), True),
            (("splits",), self.s["splits"][:1]), (("flagged",), 0), (("ids",), []),
            (("levels", "prompt", "by_domain", "math"), 10.),
            (("effects", "wrong", "unflagged"), None),
            (("effects", "native", "band"), [-1., 1.]),
            (p + ("split",), 1), (p + ("resample_error",), 1.e-12),
            (p + ("critical",), 0.), (p + ("flagged",), False),
            (e + ("mean",), float("nan")), (e + ("by_domain", "qa"), 1.),
            (e + ("scale",), False), (e + ("band", 0), nextafter(lower, 0.)),
            (e + ("pointwise",), [-1., 1.]), (e + ("unflagged",), -.1),
            (e + ("trimmed",), -.01), (e + ("removed",), 1), (e + ("ties",), 20),
        ):
            with self.subTest(path=path, value=value):
                s = deepcopy(self.s)
                target = s
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    r.render(s)

    def test_markdown_round_trip_and_all_rounded_rows(self):
        s = json.loads(json.dumps(self.s, sort_keys=True, allow_nan=False))
        self.assertIs(r.validate(s), s)
        text = r.render(s)
        self.assertEqual(text, r.render(self.s))
        self.assertTrue(text.endswith("\n"))
        for phrase in ("286,720", "3,840", "11 modulo 23", "−0.005", "frozen donor bank",
                       "All 12 comparisons", "10,000", "PCG64 seed 42",
                       "## All 240 histories, descriptive only"):
            self.assertIn(phrase, text)
        self.assertEqual(text.count("Joint 97.5%"), 2)
        self.assertEqual(text.count("Pointwise 95%"), 2)
        for i, part in enumerate(s["splits"]):
            table = text.split(f"## Split {i}\n")[1].split("### Gain by domain")[0]
            for name in NAMES[1:]:
                e = part["effects"][name]
                row = [name + " − prompt", f'{e["mean"]:+.7f}']
                for key in ("band", "pointwise"):
                    row.append("[{:+.7f}, {:+.7f}]".format(*e[key]))
                row.extend([f'{e["better"]} / {e["worse"]} / {e["ties"]}', str(e["removed"]),
                            f'{e["trimmed"]:+.7f}', f'{e["unflagged"]:+.7f}'])
                self.assertIn("| " + " | ".join(row) + " |", table)
        for key in NAMES:
            self.assertIn(f'| {key} | {s["levels"][key]["mean"]:.7f} |', text)
