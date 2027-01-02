from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np

from sketch_index import VOCAB
from sketch_shards import (check_fit, decode, encode, pack, requirements, signature, summarize,
                           transform_signature, validation)
from sketch_trial.evaluate import evaluate
from sketch_trial.features import FEATURES
from sketch_trial.projection import Transform
from sketch_trial.tests.test_features import capture, fixture
from sketch_trial.training import FITS, VALIDATION, generate, optimize


class Shards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, _, lp = fixture()
        r = capture(x, lp)
        states = np.random.default_rng(7687).normal(size=(len(x), 640)).astype(np.float32)
        t = Transform(np.zeros(64), np.full(64, 12.), np.zeros(VOCAB))
        cls.args = (x, states, r, t)
        cls.fold = {"S_even": np.ones(len(FEATURES)), "S_odd": np.zeros(len(FEATURES))}
        cls.binding = ("d"*64, "e"*64, transform_signature(t))
        cls.data = {}
        for stage, first in (("LS", None), ("FR", cls.fold)):
            expected = requirements(0, stage, *cls.binding, first)
            pair = generate(0, *cls.args, first=first)
            raw, note = encode(expected, *pair)
            cls.data[stage] = raw, note, expected, pair

    def test_round_trip(self):
        for stage, (raw, note, expected, pair) in self.data.items():
            self.assertEqual(encode(expected, *pair), (raw, note))
            for arm in stage:
                row = decode(raw, note, expected, arm)
                a = pair[0][arm]
                self.assertEqual((row.arm, row.index, row.source), (a.arm, a.index, a.source))
                np.testing.assert_array_equal(row.y, a.y)
                np.testing.assert_array_equal(row.logp, a.logp)
                for field in ("X", "ptr", "logp", "words"):
                    np.testing.assert_array_equal(getattr(row.batch, field), getattr(a.batch, field))

    def test_reject_changed_inputs(self):
        raw, note, expected, _ = self.data["FR"]
        for bad in ("capture", "code", "transform"):
            swapped = dict(expected, **{bad: "0"*64})
            with self.assertRaises(ValueError):
                decode(raw, dict(note, inputs=swapped), swapped, "R")
        with self.assertRaises(ValueError):
            decode(raw + b"x", note, expected, "R")
        with self.assertRaises(ValueError):
            decode(raw, dict(note, changed=999), expected, "F")
        with self.assertRaises(ValueError):
            decode(raw, note, expected, "S")
        with self.assertRaises(ValueError):
            requirements(192, "LS", *self.binding)
        with self.assertRaises(ValueError):
            requirements(0, "FR", *self.binding)
        self.assertEqual(expected["fold"]["source"], "S_odd")
        self.assertEqual(requirements(1, "FR", *self.binding, self.fold)["fold"]["source"],
                         "S_even")
        bad = requirements(0, "FR", *self.binding, dict(self.fold, S_odd=self.fold["S_even"]))
        with self.assertRaises(ValueError):
            decode(raw, note, bad, "R")

    def test_mixed_labels(self):
        _, _, expected, (rows, changed) = self.data["LS"]
        wrong = rows["S"].y.copy()
        wrong[1] += 1
        with self.assertRaisesRegex(ValueError, "unpaired"):
            encode(expected, dict(rows, S=replace(rows["S"], y=wrong)), changed)

    def test_exact_fit_after_restore(self):
        raw, note, expected, pair = self.data["LS"]
        a, b = pair[0]["S"], decode(raw, note, expected, "S")
        with patch.dict(FITS, S=(0, 1)):
            theta, details = optimize([a, replace(a, index=1)], "S")
            estimate, info = optimize([b, replace(b, index=1)], "S")
            np.testing.assert_array_equal(estimate, theta)
            self.assertEqual(pack(info), pack(details))
            check_fit("S", estimate, info, len(a.batch.words)*2)
            with self.assertRaises(ValueError):
                check_fit("S", estimate, dict(info, loss=10.), len(a.batch.words)*2)

    def test_validation(self):
        scores, checks = evaluate(*self.args, {k: np.zeros(len(FEATURES)) for k in "LSFR"})
        r = self.args[2]
        records = [validation(i, scores, checks, r) for i in VALIDATION]
        out = summarize(records)
        self.assertEqual((out["documents"], out["targets"]), (48, 12288))
        self.assertAlmostEqual(out["readers"]["native"]["nll"], -r["target"].mean())
        self.assertEqual(len(signature(out)), 64)
        with self.assertRaises(ValueError):
            validation(191, scores, checks, r)
        with self.assertRaises(ValueError):
            summarize(records[::-1])
        with self.assertRaises(ValueError):
            summarize(records[:-1])
