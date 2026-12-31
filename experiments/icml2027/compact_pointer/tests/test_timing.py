"""Synthetic receipts only. Load the analysis without initializing a model runtime."""

import json
import runpy
from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import numpy as np

summarize = runpy.run_path(Path(__file__).resolve().parents[1] / "timing.py")["summarize"]
LABELS = ["en"] * 3 + ["math"] * 33
SIZE = dict(
    ids=256, keys=16384, valid=256, bias=8192, recent=128, pointer=8192, log_keep=256, log_copy=256
)


def row(full=None, compact=None, changed=1):
    if full is None:
        return dict(changed=0, full_ns=[], compact_ns=[], fields={})
    return dict(
        changed=changed,
        full_ns=full,
        compact_ns=compact,
        fields={
            k: dict(elements=n, different=0, violations=0, max_absolute=0.0)
            for k, n in SIZE.items()
        },
    )


def sample():
    return dict(
        passed=True,
        views=[
            row([3, 6, 11, 4, 1000, 7], [4, 8, 4, 8, 4, 8], 2),
            row(),
            row(),
            row([2] * 6, [3] * 6),
        ],
    )


class Timing(TestCase):
    def test_orders_half_ns_and_all_raw_outliers(self):
        reports = [sample() for _ in LABELS]
        source = deepcopy(reports)
        result = summarize(LABELS, reports)
        self.assertEqual(source, reports)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertTrue(result["address_passed"])
        self.assertEqual((result["pairs"], result["histories"]), (36, 144))
        self.assertEqual((result["changed_histories"], result["changed_blocks"]), (72, 108))
        self.assertEqual(result["domains"], {"en": 3, "math": 33})
        self.assertEqual((result["draws"], result["seed"]), (10000, 42))
        durations = dict(
            primary=(8.5, 9),
            full_first=(13, 7),
            compact_first=(8, 11),
            raw=(1043, 54),
            raw_full_first=(1020, 21),
            raw_compact_first=(23, 33),
        )
        self.assertEqual(set(result["timing"]), set(durations))
        for name, (a, b) in durations.items():
            self.assertEqual(
                result["timing"][name],
                dict(
                    full_ns=a * 36,
                    compact_ns=b * 36,
                    ratio=a / b,
                    ci95=[a / b] * 2,
                    undefined_draws=0,
                ),
            )
        self.assertEqual(result["fields"]["keys"]["elements"], 72 * 16384)

    def test_stratified_whole_pair_draws(self):
        labels = ["math"] * 36
        for j in (7, 14, 29):
            labels[j] = "en"
        reports, a, b = [], [], []
        for i, label in enumerate(labels):
            x = (i + 1) ** 2 + 10000 * (label == "en")
            y = 100 - i
            reports.append(
                dict(
                    passed=True,
                    views=[row([x] * 6, [y] * 6), row([y] * 6, [i + 1] * 6), row(), row()],
                )
            )
            a.append(x + y)
            b.append(y + i + 1)
        for domains, records, num, den in (
            (labels, reports, a, b),
            (labels[::-1], reports[::-1], a[::-1], b[::-1]),
        ):
            rng = np.random.default_rng(42)
            drawn = []
            for domain in ("en", "math"):
                indices = np.array([j for j, d in enumerate(domains) if d == domain])
                drawn.append(rng.choice(indices, (10000, len(indices))))
            selections = np.concatenate(drawn, axis=1)
            boot = np.array(num)[selections].sum(1) / np.array(den)[selections].sum(1)
            expected = np.quantile(boot, [0.025, 0.975]).tolist()
            result = summarize(domains, records)["timing"]
            for stat in result.values():
                self.assertEqual(stat["ratio"], sum(num) / sum(den))
                self.assertEqual(stat["ci95"], expected)

    def test_no_drop_when_undefined(self):
        records = [dict(passed=True, views=[row() for _ in range(4)]) for _ in LABELS]
        result = summarize(LABELS, records)
        for stat in result["timing"].values():
            self.assertEqual(
                stat, dict(full_ns=0, compact_ns=0, ratio=None, ci95=None, undefined_draws=10000)
            )
        records[1] = sample()
        primary = summarize(LABELS, records)["timing"]["primary"]
        self.assertEqual((primary["full_ns"], primary["compact_ns"]), (8.5, 9))
        self.assertEqual(primary["ratio"], 8.5 / 9)
        self.assertIsNone(primary["ci95"])
        self.assertTrue(0 < primary["undefined_draws"] < 10000)

    def test_accumulators_do_not_wrap(self):
        large = 2**62
        reports = [
            dict(passed=True, views=[row([large] * 6, [large // 2] * 6), row(), row(), row()])
            for _ in LABELS
        ]
        raw = summarize(LABELS, reports)["timing"]["raw"]
        self.assertEqual(raw["full_ns"], 36 * 6 * large)
        self.assertEqual(raw["ci95"], [2.0, 2.0])

    def test_field_mismatches_are_retained(self):
        records = [sample() for _ in LABELS]
        for j in range(2):
            records[j]["passed"] = False
            f = records[j]["views"][0]["fields"]
            f["keys"].update(different=3, violations=1, max_absolute=0.25 + j)
            f["ids"].update(different=1, violations=1, max_absolute=2.0)
        result = summarize(LABELS, records)
        self.assertFalse(result["address_passed"])
        self.assertEqual(
            result["fields"]["keys"],
            dict(elements=72 * 16384, different=6, violations=2, max_absolute=1.25),
        )
        self.assertEqual(result["fields"]["ids"]["violations"], 2)

    def test_reject_bad_receipts(self):
        for change in (
            lambda p, v, f: p.update(passed=1),
            lambda p, v, f: p.update(passed=False),
            lambda p, v, f: p["views"].pop(),
            lambda p, v, f: p.update(extra=[]),
            lambda p, v, f: v.update(changed=True),
            lambda p, v, f: v.update(changed=9),
            lambda p, v, f: v.update(changed=0),
            lambda p, v, f: v.update(full_ns=[0] * 6),
            lambda p, v, f: v.update(compact_ns=[True] * 6),
            lambda p, v, f: v.update(full_ns=[1.0] * 6),
            lambda p, v, f: v.update(compact_ns=[1] * 5),
            lambda p, v, f: p["views"][1].update(full_ns=[1] * 6),
            lambda p, v, f: v["fields"].pop("recent"),
            lambda p, v, f: f.update(elements=255),
            lambda p, v, f: f.update(violations=1),
            lambda p, v, f: f.update(different=1, max_absolute=1.0),
            lambda p, v, f: f.update(different=True),
            lambda p, v, f: f.update(max_absolute=float("nan")),
            lambda p, v, f: f.update(max_absolute=1.0),
            lambda p, v, f: v["fields"]["pointer"].update(different=2049, max_absolute=1e-8),
            lambda p, v, f: v["fields"]["keys"].update(different=1, violations=1, max_absolute=1.0),
        ):
            packet = sample()
            view = packet["views"][0]
            change(packet, view, view["fields"]["ids"])
            with self.assertRaises(ValueError):
                summarize(LABELS, [sample()] * 35 + [packet])
        for labels, reports in (
            (LABELS[:-1], [sample()] * 35),
            (LABELS, [sample()] * 35),
            (["math"] * 36, [sample()] * 36),
            (["english"] + LABELS[1:], [sample()] * 36),
        ):
            with self.assertRaises(ValueError):
                summarize(labels, reports)
