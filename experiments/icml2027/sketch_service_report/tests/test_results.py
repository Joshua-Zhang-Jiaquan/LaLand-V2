"""Generated requests and an independent replay via order statistics of frequencies."""

from copy import deepcopy
import json
from math import floor, fsum
from statistics import median
import unittest

import numpy as np

import sketch_service_report as report
from sketch_service_report import stats


ORDER = (("N4", "C16", "GR", "GL"), ("C16", "GL", "N4", "GR"),
         ("GL", "GR", "C16", "N4"), ("GR", "N4", "GL", "C16"))
BYTES = {"N4": 0, "C16": 262144, "GL": 6244416, "GR": 7333976}
CUTS = ("prefill", "first", "eight", "32", "33", "closed")
PAIRS = ("C16/N4", "GL/N4", "GL/C16", "GR/N4", "GR/C16", "GR/GL")


def generated():
    blocks = []
    for slot, visits in enumerate(("0123", "2301", "0123", "2301")):
        for domain in map(int, visits):
            i = domain * 4 + slot
            runs = []
            for path in ORDER[(domain + slot) % 4]:
                j = list(BYTES).index(path)
                rate = 97 + ((i + 3 * j) % (5 + j))**2 + 2 * j
                cpu = [rate * t * 1000 + i + j * t**2 for t in (1, 2, 7, 25, 34, 36)]
                wall = [(12 + i + j) * t * 11001 for t in (1, 2, 4, 14, 16, 17)]
                runs.append(dict(path=path, cpu=cpu, wall=wall, index_bytes=BYTES[path],
                                 nll=float(51 + 2 * i + i % (j + 3) - 3 * j),
                                 hits=3 + i + j + i % (j + 1), private="omit-me"))
            blocks.append(dict(domain=domain, slot=slot, runs=runs, receipt="omit-me"))
    return blocks


def budget(all_equal=False):
    blocks = generated()
    for block in blocks:
        d, j = block["domain"], block["slot"]
        for run in block["runs"]:
            p = run["path"]
            eight = 130000 if p == "GR" else 100000
            closed = 1300000 if p == "GR" else 1000000
            if not all_equal:
                if p == "GR":
                    eight = 110000
                elif p == "N4":
                    eight = 81000 if d == 0 else 100000
                    closed = 600000 if j == 0 else 1000000
                elif p == "C16" and (d == 0 or (d, j) == (1, 0)):
                    eight = 81000
            run["cpu"] = [1000, 10000, eight, 200000, 300000, closed]
            run["wall"] = [(4 if p == "GR" else 1) * t for t in run["cpu"]]
    return blocks


def frequencies():
    # A draw is represented by sixteen document counts rather than a trace
    # of the sampled values. The source visits alternate domain orders.
    sampled = np.random.default_rng(42).integers(4, size=(10000, 16))
    sampled += 4 * (np.arange(16) // 4)
    addresses = sampled + np.arange(10000)[:, None] * 16
    return np.bincount(addresses.ravel(), minlength=160000).reshape(10000, 16)


def quantile(x, fraction):
    x = np.sort(x)
    position = (len(x) - 1) * fraction
    low = floor(position)
    return float(x[low] + (position - low) * (x[low + 1] - x[low]))


def med_p95(counts, x):
    order = np.argsort(x)
    ordered = np.asarray(x)[order]
    cumulative = counts[:, order].cumsum(axis=1)

    def at(rank):
        return ordered[(cumulative <= rank).sum(axis=1)]

    return (at(7) + at(8)) / 2, (3 * at(14) + at(15)) / 4


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks = generated()
        cls.summary = report.summarize(cls.blocks)
        cls.rows = [{run["path"]: run for run in b["runs"]}
                    for b in sorted(cls.blocks, key=lambda r: (r["domain"], r["slot"]))]
        cls.weights = frequencies()

    def limits(self, actual, values, tail=.025):
        expected = [quantile(values, q) for q in (tail, 1 - tail)]
        self.assertTrue(np.allclose(actual, expected, rtol=1e-13, atol=1e-13), (actual, expected))

    def test_replay_times_and_paired_ratios(self):
        self.assertEqual(stats._ordered(self.blocks), self.rows)
        self.assertEqual(stats.INDEX, BYTES)
        self.assertEqual(stats.PATHS, tuple(BYTES))
        different = False
        for clock in ("cpu", "wall"):
            ratios = self.summary["ratios"][clock]
            self.assertEqual(set(ratios), set(PAIRS))
            for i, cut in enumerate(CUTS):
                x = {p: [r[p][clock][i] for r in self.rows] for p in BYTES}
                for p in BYTES:
                    cell = self.summary["paths"][p][clock][cut]
                    self.assertEqual(cell["median"], median(x[p]))
                    self.assertEqual(cell["p95"], quantile(x[p], .95))
                    draws = med_p95(self.weights, x[p])
                    self.limits(cell["median_ci95"], draws[0])
                    self.limits(cell["p95_ci95"], draws[1])
                for pair in PAIRS:
                    a, b = pair.split("/")
                    v = np.asarray(x[a]) / x[b]
                    cell = ratios[pair][cut]
                    self.assertEqual(cell["median"], median(v))
                    different |= cell["median"] != median(x[a]) / median(x[b])
                    self.assertEqual(cell["faster"], int((v < 1.).sum()))
                    self.assertEqual(cell["within"], int((v <= 1.3).sum()))
                    primary = clock == "cpu" and pair in ("GR/N4", "GR/C16") and i in (2, 5)
                    key = "ci9875" if primary else "ci95"
                    self.limits(cell[key], med_p95(self.weights, v)[0], .00625 if primary else .025)
        self.assertTrue(different)

    def test_quality_over_accepted_suffixes(self):
        for p, values in self.summary["paths"].items():
            hits = sum(row[p]["hits"] for row in self.rows)
            self.assertEqual((values["hits"], values["accuracy"]), (hits, hits / 528))
            self.assertEqual(values["mean_nll"], fsum(row[p]["nll"] for row in self.rows) / 528)
            if p == "GR":
                continue
            for metric, source in (("nll", "nll"), ("accuracy", "hits")):
                vector = [r[p][source] - r["GR"][source] for r in self.rows]
                cell = self.summary["quality"][p][metric]
                self.assertEqual(cell["mean"], fsum(vector) / 528)
                self.limits(cell["ci95"], (self.weights @ vector) / 528)
        self.assertGreater(self.summary["quality"]["N4"]["nll"]["mean"], 0)
        self.assertLess(self.summary["quality"]["N4"]["accuracy"]["mean"], 0)

    def test_primary_count_and_bound_are_separate(self):
        d = report.summarize(budget())
        ratios, decision = d["ratios"]["cpu"], d["decision"]
        self.assertEqual(ratios["GR/N4"]["eight"]["within"], 12)
        self.assertTrue(decision["GR/N4"]["eight"])
        self.assertEqual(ratios["GR/N4"]["closed"]["within"], 12)
        self.assertGreater(ratios["GR/N4"]["closed"]["ci9875"][1], 1.30)
        self.assertFalse(decision["GR/N4"]["closed"])
        self.assertEqual(ratios["GR/C16"]["eight"]["within"], 11)
        self.assertLess(ratios["GR/C16"]["eight"]["ci9875"][1], 1.30)
        self.assertFalse(decision["GR/C16"]["eight"])
        self.assertTrue(decision["GR/C16"]["closed"])
        self.assertFalse(decision["all"])

    def test_equality_at_limit_and_wall_are_descriptive(self):
        d = report.summarize(budget(all_equal=True))
        self.assertTrue(d["decision"]["all"])
        self.assertEqual(d["ratios"]["cpu"]["GR/N4"]["eight"],
                         dict(median=1.3, faster=0, within=16, ci9875=[1.3, 1.3]))
        self.assertEqual(d["ratios"]["cpu"]["C16/N4"]["closed"]["faster"], 0)
        self.assertEqual(d["ratios"]["wall"]["GR/C16"]["closed"]["within"], 0)
        row = d["ratios"]["cpu"]["GR/N4"]["closed"]
        row["ci9875"][1] = 1.30000001
        row["within"] = 15
        with self.assertRaises(ValueError):
            report.validate(d)

    def test_private_fields_excluded_and_sorted_round_trip(self):
        s = self.summary
        self.assertIs(report.validate(s), s)
        wire = json.dumps(s, sort_keys=True, allow_nan=False)
        self.assertNotIn("omit-me", wire)
        self.assertNotIn('"runs"', wire)
        self.assertEqual(report.render(s), report.render(json.loads(wire)))
        for needle in ("98.75%", "3,840-token", "7,333,976", "6,244,416", "GPU serving",
                       "16 familiar", "p95 ms", "528"):
            self.assertIn(needle, report.render(s))

    def test_bad_order_bytes_or_clocks(self):
        for k, v in (("index_bytes", 1), ("hits", 34), ("hits", True), ("nll", -1.),
                     ("nll", float("nan")), ("nll", 1), ("cpu", [1, 2, 3, 4, 4, 6]),
                     ("wall", [1, 2, 3, 4, 5, 6.]), ("cpu", [0, 1, 2, 3, 4, 5])):
            blocks = deepcopy(self.blocks)
            blocks[0]["runs"][0][k] = v
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                stats._ordered(blocks)
        blocks = deepcopy(self.blocks)
        blocks[5]["runs"].reverse()
        for invalid in (blocks, self.blocks[:-1], self.blocks[::-1]):
            with self.assertRaises(ValueError):
                stats._ordered(invalid)

    def test_reject_changed_aggregate(self):
        for path, value in [
            (("decision", "all"), not self.summary["decision"]["all"]),
            (("paths", "GL", "index_bytes"), 0),
            (("paths", "N4", "cpu", "eight", "median"), .5),
            (("paths", "GR", "wall", "closed", "p95"), 1.),
            (("quality", "C16", "accuracy", "mean"), 1.),
            (("quality", "N4", "nll", "ci95"), [.1, -.1]),
            (("ratios", "wall", "GR/N4", "closed", "within"), True),
            (("ratios", "cpu", "GR/C16", "first", "ci95"), [0., 3.]),
            (("ratios", "cpu", "GL/C16", "eight", "median"), float("inf")),
        ]:
            obj = deepcopy(self.summary)
            node = obj
            for field in path[:-1]:
                node = node[field]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                report.render(obj)
