"""Generated histories only. Check paired clocks against independent reductions."""

from copy import deepcopy
from itertools import permutations
import json
from statistics import median
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ridge_cost import report

PATHS = ("C2", "C4", "E")
ORDERS = tuple(permutations(PATHS))
PAIRS = ("C4/E", "C2/E", "C4/C2")


def _generated():
    rng = np.random.default_rng(193)
    records = []
    for i in range(64):
        trials = []
        for j in range(6):
            trial = []
            for pos, path in enumerate(ORDERS[(i+j) % 6]):
                scale = 20000 + 800 * i + 700 * pos + j**3 + int(rng.integers(1000))
                cpu = dict(C2=79, C4=70 if i < 50 else 109, E=100)[path]
                wall = dict(C2=105, C4=135, E=115)[path]
                trial.append(dict(path=path, cpu=[scale * 41, scale * cpu + j],
                                  wall=[scale * cpu, scale * wall + pos]))
            trials.append(trial)
        records.append(dict(index=i, trials=trials))
    return records


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = _generated()
        cls.result = report.summarize(cls.records)

    def test_counterbalance(self):
        for i in range(64):
            self.assertEqual(tuple(report.order(i, j) for j in range(6)),
                             ORDERS[i % 6:] + ORDERS[:i % 6])
        for args in ((False, 0), (64, 1), (0, -1), (0, 6), (1, 1.)):
            with self.assertRaises(ValueError):
                report.order(*args)

    def test_each_median_position_quantile_ratio_and_interval(self):
        rng = np.random.Generator(np.random.PCG64(177313))
        # Select from four explicit domain lists instead of remapping slots.
        domains = np.arange(64).reshape(16, 4).T
        slots = rng.integers(16, size=(20000, 4, 16))
        for i, domain in enumerate(domains):
            slots[:, i] = domain[slots[:, i]]
        for clock in ("cpu", "wall"):
            for j, cut in enumerate(("trace", "score")):
                cell = self.result["clocks"][clock][cut]
                values = {}
                for p in PATHS:
                    medians, positions = [], []
                    for history in self.records:
                        rows = history["trials"]
                        medians.append(median(r[clock][j] for trial in rows for r in trial if r["path"] == p))
                        positions.append([sum(t[pos][clock][j] for t in rows if t[pos]["path"] == p)/2
                                          for pos in range(3)])
                    values[p] = np.array(medians)
                    path = cell["paths"][p]
                    self.assertEqual(path["median_ns"], median(medians))
                    self.assertEqual(path["p95_ns"], np.percentile(medians, 95))
                    self.assertEqual(path["position_ns"], list(map(median, zip(*positions))))
                for name in PAIRS:
                    a, b = name.split("/")
                    ratio = values[a] / values[b]
                    result = cell["ratios"][name]
                    self.assertEqual(result["median"], median(ratio))
                    self.assertEqual(result["faster"], int((values[a] < values[b]).sum()))
                    # Compute the two central order statistics for each draw in chunks.
                    draws = []
                    for start in range(0, 20000, 500):
                        ordered = np.sort(ratio[slots[start:start+500]].reshape(-1, 64))
                        draws.extend((ordered[:, 31] + ordered[:, 32])/2)
                    assert_allclose(result["ci95"], np.percentile(draws, [2.5, 97.5]), rtol=0., atol=1e-14)

    def test_primary_only_and_exact_thresholds(self):
        self.assertEqual(self.result["checks"], {"median": True, "upper": True, "faster": True, "pass": True})
        clocks = deepcopy(self.result["clocks"])
        self.assertEqual(clocks["wall"]["score"]["ratios"]["C4/E"]["faster"], 0)
        p = clocks["cpu"]["score"]["ratios"]["C4/E"]
        p.update(median=.9, faster=48, ci95=[.8, float(np.nextafter(1., 0.))])
        self.assertTrue(report._checks(clocks)["pass"])
        for key, value in (("median", float(np.nextafter(.9, 1.))), ("faster", 47), ("ci95", [.8, 1.])):
            old, p[key] = p[key], value
            self.assertFalse(report._checks(clocks)["pass"])
            p[key] = old

    def test_exactly_48_strict_wins_and_16_ties(self):
        records = deepcopy(self.records)
        for i, h in enumerate(records):
            for trial in h["trials"]:
                for r in trial:
                    score = 90 if r["path"] == "C4" and i < 48 else 100
                    r["cpu"] = [score - 1, score]
        s = report.summarize(records)
        primary = s["clocks"]["cpu"]["score"]["ratios"]["C4/E"]
        self.assertEqual(primary, dict(median=.9, faster=48, ci95=[.9, .9]))
        self.assertTrue(s["checks"]["pass"])

    def test_all_tied_and_round_trip(self):
        records = deepcopy(self.records)
        for h in records:
            for trial in h["trials"]:
                for r in trial:
                    r["cpu"] = [33, 44]
        s = report.summarize(records)
        self.assertFalse(s["checks"]["pass"])
        for cut in s["clocks"]["cpu"].values():
            for r in cut["ratios"].values():
                self.assertEqual(r, dict(median=1., faster=0, ci95=[1., 1.]))
        for value in (s, self.result):
            copy = json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
            self.assertIs(report.validate(copy), copy)
            table = report.render(copy)
            self.assertEqual(table, report.render(value))
            for label in ("PCG64", "First", "Second", "Third", "20,000", *PAIRS):
                self.assertIn(label, table)
            self.assertIn("**Pass**" if value["checks"]["pass"] else "**Fail**", table)

    def test_bad_records(self):
        for change in (
            lambda r: r.pop(),
            lambda r: r.reverse(),
            lambda r: r[0].update(index=False),
            lambda r: r[0].update(extra=True),
            lambda r: r[5]["trials"].pop(),
            lambda r: r[5]["trials"][1].reverse(),
            lambda r: r[5]["trials"][1].pop(),
            lambda r: r[5]["trials"][1][0].update(other=[]),
            lambda r: r[5]["trials"][1][0].pop("cpu"),
        ):
            records = deepcopy(self.records)
            change(records)
            with self.assertRaises(ValueError):
                report.summarize(records)
        records = deepcopy(self.records)
        for v in ([0, 1], [-1, 1], [2, 2], [3, 1], [True, 2], [1, 2.], [1], (1, 2)):
            for clock in ("wall", "cpu"):
                records[0]["trials"][0][0][clock] = v
                with self.assertRaises(ValueError):
                    report.summarize(records)
                records[0]["trials"][0][0][clock] = [1, 2]

    def test_invalid_aggregates_and_decisions(self):
        for change in (
            lambda s: s.update(seed=42),
            lambda s: s.update(primary="wall/score/C4/E"),
            lambda s: s.update(records=[]),
            lambda s: s["clocks"]["wall"].pop("trace"),
            lambda s: s["clocks"]["cpu"]["trace"]["paths"]["C2"].update(position_ns=[2., 3.]),
            lambda s: s["clocks"]["cpu"]["score"]["paths"]["C2"].update(median_ns=1.),
            lambda s: s["clocks"]["cpu"]["score"]["paths"]["C4"].update(p95_ns=float("nan")),
            lambda s: s["clocks"]["wall"]["trace"]["ratios"]["C4/E"].update(faster=True),
            lambda s: s["clocks"]["wall"]["trace"]["ratios"]["C2/E"].update(ci95=[1., .8]),
            lambda s: s["clocks"]["cpu"]["score"]["ratios"]["C4/E"].update(faster=47),
            lambda s: s["checks"].update(median=1),
            lambda s: s["checks"].update({"pass": False}),
        ):
            s = deepcopy(self.result)
            change(s)
            with self.assertRaises(ValueError):
                report.render(s)


if __name__ == "__main__":
    unittest.main()
