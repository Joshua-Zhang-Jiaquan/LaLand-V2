"""Generated counterbalanced trials and independent paired timing calculations."""

from collections import Counter
from copy import deepcopy
from itertools import permutations
import json
from statistics import median
import unittest

import numpy as np
from numpy.testing import assert_allclose

from ridge_inverse_cost import report

PATHS = ("C2", "I0", "I1", "E")
PAIRS = ("I1/E", "I0/E", "C2/E", "I1/C2", "I0/C2", "I1/I0")
ORDERS = (
    ("C2", "I0", "E", "I1"), ("I0", "I1", "C2", "E"),
    ("I1", "E", "I0", "C2"), ("E", "C2", "I1", "I0"),
    ("C2", "E", "I0", "I1"), ("I0", "C2", "I1", "E"),
    ("I1", "I0", "E", "C2"), ("E", "I1", "C2", "I0"),
)


def _orders(i):
    slot, domain = divmod(i, 4)
    offset = (slot * 5 + domain) % 8
    return ORDERS[offset:] + ORDERS[:offset]


def _generated():
    rng = np.random.default_rng(235)
    records = []
    for i in range(64):
        trials = []
        for j, order in enumerate(_orders(i)):
            trial = []
            for pos, path in enumerate(order):
                scale = 20000 + 800 * i + 700 * pos + j**3 + int(rng.integers(1000))
                cpu = dict(C2=91, I0=72, I1=79 if i < 52 else 112, E=100)[path]
                wall = dict(C2=123, I0=118, I1=147, E=114)[path]
                trace = dict(C2=55, I0=48, I1=62, E=51)[path]
                trial.append(dict(path=path, cpu=[scale * trace + pos, scale * cpu + j],
                                  wall=[scale * cpu + j, scale * wall + pos]))
            trials.append(trial)
        records.append(dict(index=i, trials=trials))
    return records


def _quantile(values, probability):
    ordered = sorted(values)
    index = probability * (len(ordered) - 1)
    lo = int(index)
    return ordered[lo] + (index - lo) * (ordered[lo+1] - ordered[lo])


def _interval(ratio, ids):
    # Sort the sampled ratios explicitly and interpolate both tails separately.
    draws = []
    for start in range(0, 20000, 500):
        ordered = np.sort(ratio[ids[start:start+500]].reshape(-1, 64))
        draws.extend((ordered[:, 31] + ordered[:, 32]) / 2)
    return [_quantile(draws, p) for p in (.025, .975)]


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = _generated()
        cls.result = report.summarize(cls.records)

    def test_registered_orders_positions_and_adjacent_pairs(self):
        for i in range(64):
            orders = tuple(report.order(i, j) for j in range(8))
            self.assertEqual(orders, _orders(i))
            for position in zip(*orders, strict=True):
                self.assertEqual(Counter(position), dict.fromkeys(PATHS, 2))
            adjacent = Counter(pair for trial in orders for pair in zip(trial, trial[1:]))
            self.assertEqual(adjacent, dict.fromkeys(permutations(PATHS, 2), 2))
        for d in range(4):
            for j in range(8):
                counts = Counter(report.order(i, j) for i in range(d, 64, 4))
                self.assertEqual(counts, dict.fromkeys(ORDERS, 2))
        for args in ((False, 0), (-1, 0), (64, 1), (0, -1), (0, 8), (1, 1.)):
            with self.assertRaises(ValueError):
                report.order(*args)

    def test_all_path_statistics_and_24_paired_intervals(self):
        s = self.result
        self.assertEqual((s["documents"], s["repetitions"], s["draws"], s["seed"], s["primary"]),
                         (64, 8, 20000, 177313, "cpu/score/I1/E"))
        rng = np.random.Generator(np.random.PCG64(177313))
        # Gather from explicit lists of interleaved histories per domain.
        domains = np.arange(64).reshape(16, 4).T
        ids = rng.integers(16, size=(20000, 4, 16))
        for i, domain in enumerate(domains):
            ids[:, i] = domain[ids[:, i]]
        for clock in ("cpu", "wall"):
            for j, cut in enumerate(("trace", "score")):
                cell = s["clocks"][clock][cut]
                self.assertEqual(tuple(cell["paths"]), PATHS)
                self.assertEqual(tuple(cell["ratios"]), PAIRS)
                values = {}
                for p in PATHS:
                    medians, positions = [], []
                    for history in self.records:
                        rows = history["trials"]
                        medians.append(median(r[clock][j] for trial in rows for r in trial if r["path"] == p))
                        positions.append([sum(t[pos][clock][j] for t in rows if t[pos]["path"] == p)/2
                                          for pos in range(4)])
                    values[p] = np.array(medians)
                    path = cell["paths"][p]
                    self.assertEqual(path["median_ns"], median(medians))
                    self.assertAlmostEqual(path["p95_ns"], _quantile(medians, .95), places=8)
                    self.assertEqual(path["position_ns"], list(map(median, zip(*positions))))
                for pair in PAIRS:
                    a, b = pair.split("/")
                    ratio = values[a] / values[b]
                    actual = cell["ratios"][pair]
                    self.assertEqual(actual["median"], median(ratio))
                    self.assertEqual(actual["faster"], int((values[a] < values[b]).sum()))
                    assert_allclose(actual["ci95"], _interval(ratio, ids), rtol=0., atol=1.e-14)

    def test_cpu_score_is_the_only_primary(self):
        s = self.result
        self.assertTrue(all(s["checks"].values()))
        self.assertEqual(s["clocks"]["wall"]["score"]["ratios"]["I1/E"]["faster"], 0)
        self.assertEqual(s["clocks"]["cpu"]["trace"]["ratios"]["I1/E"]["faster"], 0)
        self.assertEqual(s["clocks"]["cpu"]["score"]["ratios"]["I1/I0"]["faster"], 0)
        primary = deepcopy(s["clocks"])
        r = primary["cpu"]["score"]["ratios"]["I1/E"]
        r.update(median=.9, faster=48, ci95=[.8, float(np.nextafter(1., 0.))])
        self.assertTrue(report._checks(primary)["pass"])
        for key, value in (("median", float(np.nextafter(.9, 1.))), ("faster", 47), ("ci95", [.8, 1.])):
            old, r[key] = r[key], value
            self.assertFalse(report._checks(primary)["pass"])
            r[key] = old

    def test_decisions_from_complete_trials(self):
        records = deepcopy(self.records)
        for wins, score, expected in ((48, 90, (True, True, True)), (47, 90, (True, True, False)),
                                      (64, 91, (False, True, True)), (0, 90, (False, False, False))):
            for i, history in enumerate(records):
                for trial in history["trials"]:
                    for r in trial:
                        t = score if r["path"] == "I1" and i < wins else 100
                        r["cpu"] = [t - 1, t]
            s = report.summarize(records)
            primary = s["clocks"]["cpu"]["score"]["ratios"]["I1/E"]
            self.assertEqual(primary["faster"], wins)
            self.assertEqual(primary["median"], score / 100 if wins else 1.)
            self.assertEqual(tuple(s["checks"][k] for k in ("median", "upper", "faster")), expected)
            self.assertEqual(s["checks"]["pass"], all(expected))
            self.assertIn("**Pass**" if all(expected) else "**Fail**", report.render(s))

    def test_integer_half_nanosecond_wins_survive_rounded_ratios(self):
        records = deepcopy(self.records)
        large = 2**57
        for i, history in enumerate(records):
            for j, trial in enumerate(history["trials"]):
                for r in trial:
                    t = large
                    if r["path"] == "I1":
                        # Last 28 histories have a median exactly 0.5 ns below E.
                        t = large // 2 if i < 36 else large - int(j < 4)
                    r["cpu"] = [1, t]
        s = report.summarize(records)
        primary = s["clocks"]["cpu"]["score"]["ratios"]["I1/E"]
        self.assertEqual(primary, dict(median=.5, faster=64, ci95=[.5, 1.]))
        self.assertEqual(s["checks"], {"median": True, "upper": False, "faster": True, "pass": False})

    def test_repeated_reduction_sorted_json_and_all_table_rows(self):
        s = self.result
        self.assertEqual(s, report.summarize(self.records))
        restored = json.loads(json.dumps(s, sort_keys=True, allow_nan=False))
        self.assertIs(report.validate(restored), restored)
        table = report.render(restored)
        self.assertEqual(table, report.render(s))
        self.assertIn("Fourth", table)
        self.assertIn("PCG64 seed 177313", table)
        expected_times, expected_ratios = [], []
        for clock in ("cpu", "wall"):
            for cut in ("trace", "score"):
                cell = s["clocks"][clock][cut]
                for p in PATHS:
                    row = cell["paths"][p]
                    times = (row["median_ns"], row["p95_ns"], *row["position_ns"])
                    expected_times.append([clock, cut, p, *(f"{t/1e6:.6f}" for t in times)])
                for pair in PAIRS:
                    row = cell["ratios"][pair]
                    lo, hi = row["ci95"]
                    expected_ratios.append([clock, cut, pair, f'{row["median"]:.6f}',
                                            f'[{lo:.6f}, {hi:.6f}]', str(row["faster"])])
        rows = [line[2:-2].split(" | ") for line in table.splitlines()
                if line.startswith(("| cpu |", "| wall |"))]
        self.assertEqual(rows, expected_times + expected_ratios)

    def test_malformed_histories_and_trials(self):
        for change in (
            lambda r: r.pop(),
            lambda r: r.reverse(),
            lambda r: r[0].update(index=False),
            lambda r: r[1].update(extra=True),
            lambda r: r[3].update(trials=tuple(r[3]["trials"])),
            lambda r: r[5]["trials"].pop(),
            lambda r: r[5]["trials"].reverse(),
            lambda r: r[5]["trials"][1].reverse(),
            lambda r: r[5]["trials"][1].pop(),
            lambda r: r[5]["trials"][1][0].update(other=[]),
            lambda r: r[5]["trials"][1][0].pop("wall"),
            lambda r: r[5]["trials"][1][0].update(path="C4"),
        ):
            records = deepcopy(self.records)
            change(records)
            with self.assertRaises(ValueError):
                report.summarize(records)

    def test_both_clocks_need_two_positive_increasing_integer_cuts(self):
        records = deepcopy(self.records)
        timing = records[0]["trials"][0][0]
        for clock in ("cpu", "wall"):
            original = timing[clock]
            for v in ([0, 1], [-1, 1], [2, 2], [3, 1], [True, 2], [1, 2.], [1], (1, 2), [1, 2, 3]):
                timing[clock] = v
                with self.assertRaises(ValueError):
                    report.summarize(records)
            timing[clock] = original

    def test_reject_tampered_public_values_and_decisions(self):
        for change in (
            lambda s: s.update(seed=42),
            lambda s: s.update(primary="cpu/score/I0/E"),
            lambda s: s.update(repetitions=6),
            lambda s: s.update(records=[]),
            lambda s: s["clocks"]["wall"].pop("trace"),
            lambda s: s["clocks"]["cpu"]["trace"]["paths"]["I0"].update(position_ns=[1., 2., 3.]),
            lambda s: s["clocks"]["cpu"]["score"]["paths"]["C2"].update(median_ns=1.),
            lambda s: s["clocks"]["cpu"]["score"]["paths"]["E"].update(p95_ns=float("nan")),
            lambda s: s["clocks"]["wall"]["trace"]["ratios"]["I1/E"].update(faster=True),
            lambda s: s["clocks"]["wall"]["score"]["ratios"]["I0/E"].update(faster=65),
            lambda s: s["clocks"]["wall"]["trace"]["ratios"]["C2/E"].update(ci95=[1., .8]),
            lambda s: s["clocks"]["cpu"]["score"]["ratios"]["I1/E"].update(median=.91),
            lambda s: s["clocks"]["cpu"]["score"]["ratios"].pop("I1/I0"),
            lambda s: s["checks"].update(median=1),
            lambda s: s["checks"].update({"pass": False}),
        ):
            s = deepcopy(self.result)
            change(s)
            with self.assertRaises(ValueError):
                report.render(s)

    def test_pair_counts_must_describe_the_same_histories(self):
        # Every history with I1 faster than C2 and C2 faster than E must
        # also have I1 faster than E. The altered count alone looks plausible.
        s = deepcopy(self.result)
        ratios = s["clocks"]["cpu"]["score"]["ratios"]
        self.assertEqual(ratios["C2/E"]["faster"], 64)
        ratios["I1/E"]["faster"] = ratios["I1/C2"]["faster"] - 1
        self.assertGreaterEqual(ratios["I1/E"]["faster"], 48)
        with self.assertRaisesRegex(ValueError, "paired wins"):
            report.validate(s)


if __name__ == "__main__":
    unittest.main()
