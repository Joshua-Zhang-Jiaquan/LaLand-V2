"""Synthetic equality quartets. No reader, data files or numerical libraries."""

from hashlib import sha256
import json
import math
import random
from unittest import TestCase

from equality_probe.statistics import summarize


def _records():
    rows = []
    for n in (640, 1280):
        for i in range(24):
            pin = sha256(f"synthetic {n} {i}".encode()).hexdigest()
            for arm in ("P1", "D1", "P2", "D2"):
                modes = ["intact", "no_linear", "no_sparse", "no_memory"]
                if arm in ("P2", "D2"):
                    modes.append("no_feedback")
                for mode in modes:
                    # An additive margin, including ties in one family.
                    m = [2., 1., -1., -2.]
                    if mode in ("no_memory", "no_feedback"):
                        m = [0.] * 4
                    if mode == "intact" and arm in ("P2", "D2"):
                        s = i / 8 * (n // 640) * (2 if arm == "D2" else 1)
                        m = [s, -s, -s, s]
                    losses, greedy = [], []
                    for j, value in enumerate(m):
                        # Score a full vocabulary. An unrelated token beats both
                        # answer candidates in one otherwise strict quartet.
                        logits = [-32.] * 96
                        logits[90], logits[91] = 0., value
                        if i == 1 and j == 0 and mode == "intact" and arm.endswith("2"):
                            logits[7] = 5.
                        target = 91 if j in (0, 3) else 90
                        losses.append(math.log(sum(map(math.exp, logits))) - logits[target])
                        greedy.append(logits.index(max(logits)))
                    rows.append(dict(
                        arm=arm, mode=mode, length=n, family=i, digest=pin,
                        greedy=greedy, nll=losses, margin=m, hits=[i != 0, True, True, True],
                    ))
    return rows


class Statistics(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = _records()
        random.Random(73).shuffle(cls.rows)
        cls.result = summarize(cls.rows)

    def test_complete_design_and_signs(self):
        out = self.result
        self.assertEqual(set(out["lengths"]), {"640", "1280"})
        self.assertEqual((out["bootstrap"]["families"], out["bootstrap"]["rows"]), (24, 96))
        pairs = {"P2-P1": ("P2", "P1", "intact"), "D2-D1": ("D2", "D1", "intact")}
        for arm in ("P1", "D1", "P2", "D2"):
            for mode in ["no_linear", "no_sparse", "no_memory"] + (
                ["no_feedback"] if arm.endswith("2") else []
            ):
                pairs[f"{arm}-{mode}"] = arm, arm, mode
        for level in out["lengths"].values():
            arms, effects = level["arms"], level["contrasts"]
            self.assertEqual(set(effects), set(pairs))
            self.assertEqual(sum(map(len, arms.values())), 18)
            for k, (a, b, mode) in pairs.items():
                self.assertEqual(set(effects[k]), {"accuracy", "nll", "signed_margin",
                                                  "all_strict", "all_greedy"})
                for metric, result in effects[k].items():
                    expected = arms[a]["intact"][metric] - arms[b][mode][metric]
                    self.assertAlmostEqual(result["mean"], expected)
                    lo, hi = result["ci95"]
                    self.assertLessEqual(lo, hi)
            self.assertLess(effects["P2-P1"]["nll"]["mean"], 0)
            self.assertEqual(effects["P1-no_sparse"]["nll"], {"mean": 0., "ci95": [0., 0.]})

    def test_full_vocabulary_ties_interaction_and_routes(self):
        arms = self.result["lengths"]["640"]["arms"]
        p = arms["P2"]["intact"]
        self.assertEqual((p["greedy_correct"], p["accuracy"]), (93, 93 / 96))
        self.assertEqual((p["greedy_families"], p["all_greedy"]), (22, 22 / 24))
        self.assertEqual((p["strict_families"], p["all_strict"]), (23, 23 / 24))
        self.assertEqual((p["hit_rows"], p["miss_rows"]), (95, 1))
        self.assertEqual(p["signed_margin"], 11.5 / 8)
        self.assertEqual(arms["P1"]["intact"]["signed_margin"], 0.)
        tied = arms["P2"]["no_memory"]
        self.assertEqual((tied["accuracy"], tied["strict_families"]), (0.5, 0))
        self.assertIsNone(tied["hit_rows"])
        self.assertIsNone(tied["miss_rows"])

    def test_direct_resampling_of_whole_families(self):
        rng = random.Random(42)
        draws = [tuple(rng.choice(range(24)) for _ in range(24)) for _ in range(10000)]
        for name, values in {
            "signed_margin": [i / 8 for i in range(24)],
            "accuracy": [0., 0.25] + [0.5] * 22,
            "all_greedy": [0.] * 2 + [1.] * 22,
            "all_strict": [0.] + [1.] * 23,
        }.items():
            means = sorted(sum(values[i] for i in ids) / 24 for ids in draws)
            lo = (means[249] + 39 * means[250]) / 40
            hi = (39 * means[9749] + means[9750]) / 40
            for n, level in self.result["lengths"].items():
                for key in ("P2-P1", "D2-D1", "P2-no_feedback", "D2-no_feedback"):
                    scale = (int(n) // 640) * (2 if key.startswith("D") else 1)
                    factor = scale if name == "signed_margin" else 1
                    ci = level["contrasts"][key][name]["ci95"]
                    self.assertAlmostEqual(ci[0], factor * lo, places=12)
                    self.assertAlmostEqual(ci[1], factor * hi, places=12)

        # Also check interpolation between distinct continuous NLL draws.
        losses = {
            (r["arm"], r["family"]): math.fsum(r["nll"]) / 4 for r in self.rows
            if r["mode"] == "intact" and r["length"] == 640
        }
        means = sorted(
            math.fsum(losses["P2", i] - losses["P1", i] for i in ids) / 24 for ids in draws
        )
        ci = self.result["lengths"]["640"]["contrasts"]["P2-P1"]["nll"]["ci95"]
        self.assertAlmostEqual(ci[0], (means[249] + 39 * means[250]) / 40, places=12)
        self.assertAlmostEqual(ci[1], (39 * means[9749] + means[9750]) / 40, places=12)

    def test_permutation_independence_and_no_identifier_export(self):
        rng = random.getstate()
        self.assertEqual(summarize(self.rows[::-1]), self.result)
        self.assertEqual(random.getstate(), rng)
        raw = json.dumps(self.result, allow_nan=False)
        self.assertEqual(json.loads(raw), self.result)
        for field in ("digest", "family", "margin", "greedy", "hits"):
            self.assertNotIn(f'"{field}"', raw)
        self.assertNotIn(self.rows[0]["digest"], raw)

    def test_bad_rows_fail_closed(self):
        for changes in (
            dict(family=True), dict(family=24), dict(length=640.), dict(arm="P3"),
            dict(arm="P1", mode="no_feedback"), dict(digest="A"*64), dict(extra=False),
            dict(margin=[0, 1., 2., 3.]), dict(margin=[float("inf")]*4),
            dict(nll=[0.]*3), dict(nll=[float("nan")]*4), dict(nll=[-1.]*4),
            dict(hits=[1]*4), dict(greedy=[-1]*4), dict(greedy=[True]*4),
            dict(digest="0"*64),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                summarize([dict(self.rows[0], **changes), *self.rows[1:]])
        for rows in (self.rows[:-1], [self.rows[1], *self.rows[1:]],
                     [dict(r, digest="0"*64) for r in self.rows]):
            with self.assertRaises(ValueError):
                summarize(rows)
        for key in ("margin", "nll"):
            rows = self.rows.copy()
            i = next(i for i, row in enumerate(rows) if row["mode"] == "no_memory")
            rows[i] = dict(rows[i], **{key: [0.1, 0., 0., 0.]})
            with self.assertRaisesRegex(ValueError, "joint memory"):
                summarize(rows)
