"""Generated documents and a direct resampling oracle for the public aggregate."""

from copy import deepcopy
import json
from math import nextafter
import unittest

import numpy as np

from endpoint_correction.stats import DOMAINS, check, summarize


def panel():
    rows, columns = [], {}
    for d, domain in enumerate(("english", "chinese", "math", "qa")):
        for i in range(64):
            row = dict(domain=domain, id=i)
            gains = {}
            for w, width in enumerate(("short", "long")):
                level = 4.0 + d + (i - w) / 256
                a = (i % 9 - 4) * (1 - 2 * w) / 128
                b = ((3 * i + d) % 7 - 3 - w) / 256
                c = ((5 * i + d) % 11 - 5 + w) / 512
                k = (i % 5 - 2 + 16 * w) / 128
                row[width] = dict(
                    live=level - a - b - c,
                    state_only=level - a,
                    bias_only=level - b,
                    neither=level,
                    neither_no_pointer=level + 0.5,
                    bias_only_no_pointer=level + 0.5,
                    live_no_pointer=level + 0.5 - k,
                    state_only_no_pointer=level + 0.5 - k,
                )
                gains[width] = dict(
                    total=a + b + c, state=a, bias=b, interaction=c, no_pointer=k
                )
            gains["change"] = {
                key: v - gains["short"][key] for key, v in gains["long"].items()
            }
            for width, values in gains.items():
                for key, v in values.items():
                    columns.setdefault((width, key), []).append(v)
            rows.append(row)
    return rows, columns


class TestStatistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.columns = panel()
        cls.out = summarize(cls.rows)

    def means(self, record, values):
        self.assertEqual(record["mean"], sum(values) / 256)
        self.assertEqual(
            record["by_domain"],
            {d: sum(values[i * 64 : (i + 1) * 64]) / 64 for i, d in enumerate(DOMAINS)},
        )

    def test_levels_and_signs(self):
        public = json.loads(json.dumps(self.out, sort_keys=True, allow_nan=False))
        self.assertEqual(check(public), self.out)
        for width in ("short", "long"):
            for k, level in public["losses"][width].items():
                self.means(level, [r[width][k] for r in self.rows])
        for (w, k), values in self.columns.items():
            record = public["gains"][w][k]
            self.means(record, values)
            self.assertEqual(record["positive"], sum(v > 0 for v in values))
            self.assertEqual(record["negative"], sum(v < 0 for v in values))
            self.assertEqual(record["tied"], values.count(0))

    def test_resample_whole_documents(self):
        rng = np.random.default_rng(42)
        draws = np.zeros((len(self.columns), 10000))
        for d in range(4):
            ids = rng.integers(64, size=(10000, 64)) + 64 * d
            for out, column in zip(draws, self.columns.values()):
                out += np.array(column)[ids].sum(axis=1) / 256
        draws.sort(axis=1)
        for (w, k), scores in zip(self.columns, draws):
            lo, hi = self.out["gains"][w][k]["ci95"]
            self.assertAlmostEqual(
                lo, 0.025 * scores[249] + 0.975 * scores[250], places=13
            )
            self.assertAlmostEqual(
                hi, 0.975 * scores[9749] + 0.025 * scores[9750], places=13
            )
        self.assertEqual(
            self.out["gains"]["change"]["no_pointer"]["ci95"], [0.125, 0.125]
        )

    def test_ties(self):
        rows = deepcopy(self.rows)
        for row in rows:
            for w in ("short", "long"):
                row[w] = dict.fromkeys(row[w], 3.0)
        summary = summarize(rows)
        for group in summary["gains"].values():
            for gain in group.values():
                self.assertEqual(gain["ci95"], [0.0, 0.0])
                self.assertEqual(gain["tied"], 256)
        summary["gains"]["change"]["total"]["ci95"][0] = -1e-9
        with self.assertRaises(ValueError):
            check(summary)

    def test_reject_records(self):
        for rows in (self.rows[:-1], self.rows[::-1], self.rows[64:] + self.rows[:64]):
            with self.assertRaises(ValueError):
                summarize(rows)
        for k, bad in (("domain", "qa"), ("id", False), ("extra", 0)):
            with self.assertRaises(ValueError):
                summarize([{**self.rows[0], k: bad}] + self.rows[1:])
        for value in [True, np.float64(1), 1, 0.0, -1.0, float("nan"), float("inf")]:
            r = deepcopy(self.rows[-1])
            r["short"]["live"] = value
            with self.assertRaises(ValueError):
                summarize(self.rows[:-1] + [r])
        for k in ("live_no_pointer", "neither_no_pointer"):
            r = deepcopy(self.rows[-1])
            r["long"][k] = nextafter(r["long"][k], 0.0)
            with self.assertRaises(ValueError):
                summarize(self.rows[:-1] + [r])

    def test_reject_summary(self):
        for field, value in [
            ("documents", 256.0),
            ("bootstrap.draws", 9999),
            ("unexpected", 1),
            ("losses.long.live.mean", float("nan")),
            ("losses.short.neither.mean", 1),
            ("losses.long.bias_only_no_pointer.by_domain.qa", 1.0),
            ("gains.change.total.negative", True),
            ("gains.short.total.tied", 256),
            ("gains.change.bias.ci95", [0.1, -0.1]),
            ("gains.change.state.ci95", [0.0, float("inf")]),
            ("gains.short.state.ci95", [-10000.0, 0.0]),
            ("gains.long.no_pointer.ci95", [-1.0, 1.0]),
        ]:
            bad = deepcopy(self.out)
            node = bad
            *path, key = field.split(".")
            for k in path:
                node = node[k]
            node[key] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(bad)
        for w, k in (("long", "interaction"), ("change", "total")):
            bad = deepcopy(self.out)
            rec = bad["gains"][w][k]
            rec["mean"] += 0.001
            rec["by_domain"]["math"] += 0.004
            with self.assertRaises(ValueError):
                check(bad)
