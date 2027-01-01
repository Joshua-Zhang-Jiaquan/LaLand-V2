"""Generated values with independently drawn paired document indices."""

from copy import deepcopy
import json
import math
import unittest

import numpy as np

from first_read.stats import compare

DOMAINS = ("english", "chinese", "math", "qa")


def generated():
    rows = []
    for d, domain in enumerate(DOMAINS):
        for i in range(64):
            row = dict(domain=domain, id=i)
            for j, w in enumerate(("short", "long")):
                values = row[w] = {}
                for k, tag in enumerate(("", "_no_pointer")):
                    one = 2. + d + k / 2 + (i + 3 * j) / 128
                    off = one - ((i % 9) - 2 + d * j + k) / 256
                    live = off - ((i % 7) - 4 + j - 2 * k) / 512
                    values.update({"one" + tag: one, "off" + tag: off, "live" + tag: live})
            rows.append(row)
    return rows


def oracle(rows):
    columns = {}
    for h, suffix in (("native", ""), ("no_pointer", "_no_pointer")):
        for mode in ("one", "off", "live"):
            for w in ("short", "long"):
                columns[h, w, mode] = np.array([r[w][mode + suffix] for r in rows])
            columns[h, "gain", mode] = columns[h, "short", mode] - columns[h, "long", mode]
    # Directly reindex whole observations, then form treatment differences
    # and ratios of resampled levels independently of the frequency matrix.
    rng = np.random.default_rng(42)
    draws = {key: np.zeros(10000) for key in columns}
    for d in range(4):
        ids = rng.integers(64, size=(10000, 64)) + d * 64
        for name, values in columns.items():
            draws[name] += values[ids].sum(1) / 256
    return columns, draws


class FirstRead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generated()
        cls.expected, cls.draws = oracle(cls.rows)
        cls.result = compare(cls.rows)

    def assertMeans(self, record, x):
        self.assertEqual(record["mean"], x.mean())
        self.assertEqual(record["by_domain"], dict(zip(DOMAINS, x.reshape(4, 64).mean(1))))

    def test_all_levels_contrasts_and_intervals(self):
        self.assertEqual(json.loads(json.dumps(self.result, allow_nan=False)), self.result)
        self.assertEqual(self.result["documents"], 256)
        pairs = dict(trained=("one", "live"), same_reads=("one", "off"),
                     immediate=("off", "live"))
        for h in ("native", "no_pointer"):
            for w in ("short", "long", "gain"):
                results = self.result["heads"][h][w]
                for k in ("one", "live", "off"):
                    self.assertMeans(results["levels"][k], self.expected[h, w, k])
                effects = results["contrasts"]
                for k, (left, right) in pairs.items():
                    a, b = (h, w, left), (h, w, right)
                    if w == "gain":
                        a, b = b, a
                    self.assertMeans(effects[k], self.expected[a] - self.expected[b])
                    bounds = np.percentile(self.draws[a] - self.draws[b], (2.5, 97.5))
                    self.assertEqual(effects[k]["ci95"], bounds.tolist())
                self.assertEqual(effects["trained"]["mean"],
                                 effects["same_reads"]["mean"] + effects["immediate"]["mean"])

    def test_ratio_of_paired_means(self):
        primary = self.result["primary"]
        for effect, left, right, base, q, endpoint in (
            ("retained_percent", "one", "off", "one", 2.5, "lower95"),
            ("degradation_percent", "off", "live", "live", 97.5, "upper95"),
        ):
            def ratio(data):
                a, b, c = (data["native", "long", k] for k in (left, right, base))
                return 100 * (a - b) / c

            mean = ratio({k: v.mean() for k, v in self.expected.items()})
            domain = ratio({k: v.reshape(4, 64).mean(1) for k, v in self.expected.items()})
            self.assertNotAlmostEqual(mean, ratio(self.expected).mean())
            self.assertAlmostEqual(primary[effect]["mean"], mean)
            self.assertEqual(primary[effect]["by_domain"], dict(zip(DOMAINS, domain)))
            self.assertAlmostEqual(primary[effect][endpoint], np.percentile(ratio(self.draws), q))

    def test_strict_bounds_and_scope(self):
        rows = generated()
        for one, off, passes in ((1010, 1000, True), (1000, 1000, False),
                                 (1010, 1001, False), (1010, 1002, False)):
            for r in rows:
                r["long"].update(one=one / 256, off=off / 256, live=1000 / 256)
            decision = compare(rows)["primary"]
            self.assertIs(decision["passes"], passes)
            self.assertEqual(decision["degradation_percent"]["upper95"], (off - 1000) / 10)
            self.assertEqual(decision["retained_percent"]["lower95"], 100 * (one - off) / one)

    def test_reject_malformed(self):
        for rows in (self.rows[:-1], self.rows[::-1], tuple(self.rows)):
            with self.assertRaises(ValueError):
                compare(rows)
        for key, value in (("domain", "math"), ("id", False), ("extra", None)):
            with self.assertRaises(ValueError):
                compare([{**self.rows[0], key: value}, *self.rows[1:]])
        for v in (True, 1, 0., -1., math.inf, math.nan, np.float64(1.)):
            bad = deepcopy(self.rows[-1])
            bad["short"]["off_no_pointer"] = v
            with self.assertRaises(ValueError):
                compare(self.rows[:-1] + [bad])
        bad = deepcopy(self.rows[-1])
        del bad["long"]["one"]
        with self.assertRaises(ValueError):
            compare(self.rows[:-1] + [bad])
