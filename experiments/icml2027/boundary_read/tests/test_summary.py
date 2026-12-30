import json
import math
import unittest

import numpy as np

from boundary_read.summary import ARMS, summarize


def generated():
    rows = []
    for i in range(40):
        row = dict(language="english" if i < 20 else "chinese")
        for history in ("intact", "removed"):
            intact = history == "intact"
            cells = {}
            for arm in ARMS:
                loss = 4.0 + i / 16
                hit = int(arm == "evidence")
                exact = int(i % 4 in ((0, 2) if intact else (1, 2)))
                if arm == "full":
                    exact = int(i % 4 in ((1, 2, 3) if intact else (0, 2)))
                    hit = int(i % 3 == 1)
                    loss += math.sin(i + 1) if intact else i / 40
                if arm == "evidence":
                    loss += (-0.25 if i < 20 else 0.5) if intact else 1
                first = int(exact or i % 5 == 0)
                cells[arm] = dict(nll=loss, first=first, exact=exact, hit=hit)
            row[history] = cells
        rows.append(row)
    return rows


def interval(values):
    """Independent linear interpolation of the two registered order statistics."""
    ordered = sorted(values)
    result = []
    for p in (0.025, 0.975):
        rank = p * (len(ordered) - 1)
        i = int(rank)
        result.append(ordered[i] + (ordered[i + 1] - ordered[i]) * (rank - i))
    return result


class Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generated()
        cls.result = summarize(cls.rows)

    def test_case_free(self):
        def aggregates(part):
            for key, value in part.items():
                if isinstance(value, dict):
                    aggregates(value)
                elif key == "ci95":
                    self.assertEqual(len(value), 2)
                    self.assertLessEqual(*value)
                else:
                    self.assertIn(type(value), (int, float))

        result = self.result
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        aggregates(result)
        self.assertEqual((result["draws"], result["seed"]), (10000, 20261230))
        self.assertEqual(result["overall"]["queries"], 40)
        self.assertEqual(set(result["languages"]), {"english", "chinese"})
        for language in result["languages"].values():
            self.assertEqual(language["queries"], 20)
        self.assertEqual(set(result["primary"]), {"evidence_minus_wrong", "full_minus_native"})

    def test_strata_and_signs(self):
        # Constant effects within each language yield a point interval only with stratification.
        self.assertEqual(
            self.result["primary"]["evidence_minus_wrong"],
            dict(estimate=0.125, ci95=[0.125, 0.125], gains=20, losses=20, ties=0),
        )
        overall = self.result["overall"]
        self.assertEqual(
            overall["contrasts"]["evidence_minus_wrong"]["removed"]["nll"]["estimate"], 1
        )
        for history in ("intact", "removed"):
            self.assertEqual(overall["arms"]["evidence"][history]["hit"], 40)
            self.assertEqual(overall["arms"]["wrong"][history]["hit"], 0)
            self.assertEqual(overall["contrasts"]["cube_minus_native"][history]["nll"]["ties"], 40)

    def test_net_exact_two_point_swings(self):
        overall = self.result["overall"]
        self.assertEqual(overall["arms"]["native"]["net_exact"], 0)
        self.assertEqual(overall["arms"]["full"]["net_exact"], 10)
        net = overall["contrasts"]["full_minus_native"]["net_exact"]
        self.assertEqual(net["estimate"], 0.25)
        self.assertEqual((net["gains"], net["losses"], net["ties"]), (20, 10, 10))

    def test_paired_draws_against_direct_language_indexing(self):
        rng = np.random.Generator(np.random.PCG64(20261230))
        draws = rng.integers(0, 20, (10000, 2, 20))
        for history, metric in (
            ("intact", "nll"),
            ("removed", "first"),
            ("intact", "exact"),
            ("removed", "hit"),
            (None, "net_exact"),
        ):
            if history is None:
                delta = [-2, 2, 0, 1] * 10
            else:
                delta = [
                    r[history]["full"][metric] - r[history]["native"][metric] for r in self.rows
                ]
            lang = [
                np.array(delta[:20])[draws[:, 0]].mean(1),
                np.array(delta[20:])[draws[:, 1]].mean(1),
            ]
            for group, values, samples in (
                (self.result["overall"], delta, (lang[0] + lang[1]) / 2),
                (self.result["languages"]["english"], delta[:20], lang[0]),
                (self.result["languages"]["chinese"], delta[20:], lang[1]),
            ):
                pair = group["contrasts"]["full_minus_native"]
                effect = pair[history][metric] if history else pair[metric]
                self.assertAlmostEqual(effect["estimate"], math.fsum(values) / len(values))
                for actual, expected in zip(effect["ci95"], interval(samples), strict=True):
                    self.assertAlmostEqual(actual, expected, places=14)

    def test_bad_panel(self):
        for change in (
            lambda r: r.pop(),
            lambda r: r.reverse(),
            lambda r: r[21].update(language="english"),
            lambda r: r[21].update(model="extra"),
            lambda r: r[0].pop("removed"),
            lambda r: r[39]["removed"].pop("singles"),
            lambda r: r[18]["intact"]["exact"].update(extra=0),
        ):
            rows = generated()
            change(rows)
            with self.assertRaises(ValueError):
                summarize(rows)

    def test_bad_outcomes(self):
        for bad in (
            dict(nll=0),
            dict(nll=True),
            dict(nll=-0.1),
            dict(nll=math.inf),
            dict(nll=math.nan),
            dict(hit=False),
            dict(first=1.0),
            dict(exact=2),
            dict(exact=1, first=0),
        ):
            rows = generated()
            rows[0]["removed"]["cube"].update(bad)
            with self.assertRaises(ValueError):
                summarize(rows)
        for history in ("intact", "removed"):
            for arm in ("evidence", "wrong"):
                rows = generated()
                rows[0][history][arm]["hit"] ^= 1
                with self.assertRaisesRegex(ValueError, "Oracle"):
                    summarize(rows)
