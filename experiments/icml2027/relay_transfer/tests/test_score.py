"""Blind synthetic score fixtures. No model outputs or external sources."""

import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from relay_transfer import panel, score


def predict(ids, confidence=0.4):
    return dict(ids=list(ids), confidence=confidence)


def fixtures():
    records = []
    for _, label in panel.cases():
        c = label.condition
        pair = [label.anchor, label.reply]
        eligible = c not in ("gap", "broken") or (c == "broken" and label.h >= 6)
        if c == "crowd_late":
            pair, eligible = [0, 1], False
        # A fixed-key shortcut is correct on half of the main prompts but
        # never on both worlds. Only one family per stratum crosses correctly.
        actual = predict(label.other if label.x or c in panel.CROWD else label.payload)
        revised = predict(label.payload if not label.x or label.family < 8 else label.foil, 0.9)
        reverse = predict(label.payload[:1] + label.other[1:], 0.75)
        if c in panel.NEGATIVES:
            revised = predict(label.conflict, 0.9)
            reverse = predict(label.tail or label.foil, 0.65)
        records.append(
            dict(
                address=pair,
                eligible=eligible,
                predictions=dict(
                    actual=actual,
                    intermediate=revised if eligible else actual,
                    reversed=reverse if eligible else actual,
                ),
            )
        )
    return records


class TestAggregate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = fixtures()
        original = copy.deepcopy(cls.records)
        cls.result = score.aggregate(cls.records)
        if original != cls.records:
            raise AssertionError("scoring mutated frozen inputs")

    def test_correct_on_both_worlds_and_family_draws(self):
        main = self.result["conditions"]["main"]
        self.assertEqual(main["queries"], 128)
        self.assertEqual(main["methods"]["actual"]["exact"], 64)
        self.assertEqual(main["methods"]["intermediate"]["exact"], 80)
        self.assertEqual(main["methods"]["reversed"]["first"], 128)
        self.assertEqual(main["methods"]["reversed"]["exact"], 0)
        result = self.result["primary"]
        self.assertEqual(result["key_pairs"], 64)
        methods = result["methods"]
        self.assertEqual(methods["actual"]["unchanged"], 64)
        self.assertEqual(methods["actual"]["rate"], 0.0)
        self.assertEqual(methods["intermediate"]["exact_both"], 16)
        self.assertEqual(
            methods["intermediate"]["given_complete"], dict(count=16, total=64, rate=0.25)
        )
        difference = result["effects"]["intermediate_minus_actual"]
        self.assertEqual((difference["wins"], difference["losses"]), (16, 0))
        self.assertEqual(difference["families_improved"], 8)
        self.assertEqual(difference["delta"], 0.25)
        # A draw of replicate zero wins both keys in its stratum.
        draws = np.random.default_rng(42).integers(4, size=(10000, 8, 4))
        expected = np.quantile((draws == 0).mean(axis=(1, 2)), [0.025, 0.975]).tolist()
        self.assertEqual(difference["ci95"], expected)
        self.assertEqual(methods["intermediate"]["ci95"], expected)
        self.assertEqual(self.result["topology"]["near"]["queries"], 64)
        self.assertEqual(self.result["topology"]["distant"]["queries"], 64)
        self.assertEqual(self.result["topology"]["full_tail"]["queries"], 96)
        self.assertEqual(sum(v["queries"] for v in self.result["topology"]["strata"].values()), 128)

    def test_negative_controls_and_confidence(self):
        for c in panel.NEGATIVES:
            condition = self.result["conditions"][c]
            self.assertEqual(condition["queries"], 32)
            self.assertNotIn("complete", condition)
            for entry in condition["methods"].values():
                self.assertNotIn("exact", entry)
                self.assertNotIn("first", entry)
                self.assertEqual(sum(entry["commitments"].values()), 32)
            self.assertNotIn(
                "exact", self.result["controls"][c + "_minus_main"]["methods"]["actual"]
            )
        gap = self.result["conditions"]["gap"]
        self.assertEqual(gap["eligible"], 0)
        self.assertEqual(gap["methods"]["intermediate"]["changed"], 0)
        ambiguous = self.result["conditions"]["ambiguous"]
        self.assertEqual(ambiguous["eligible"], 32)
        self.assertEqual(ambiguous["methods"]["intermediate"]["commitments"]["conflict"], 32)
        self.assertEqual(ambiguous["methods"]["intermediate"]["high_rate"], 1.0)
        self.assertAlmostEqual(ambiguous["methods"]["intermediate"]["confidence"], 0.9)
        self.assertEqual(ambiguous["methods"]["reversed"]["tail_given_available"]["total"], 24)
        delta = ambiguous["effects"]["intermediate_minus_actual"]
        self.assertAlmostEqual(delta["confidence"]["delta"], 0.5)
        self.assertEqual(delta["high_confidence"]["ci95"], [1.0, 1.0])
        matched = self.result["controls"]["ambiguous_minus_main"]
        self.assertEqual(matched["methods"]["intermediate"]["conflict"]["delta"], 1.0)
        self.assertEqual(matched["methods"]["intermediate"]["payload"]["delta"], -1.0)

    def test_crowd_misses_keep_denominators(self):
        late = self.result["conditions"]["crowd_late"]
        self.assertEqual(late["complete"], 0)
        self.assertEqual(late["methods"]["intermediate"]["exact_rate"], 0.0)
        self.assertEqual(
            late["methods"]["intermediate"]["given_complete"], dict(count=0, total=0, rate=None)
        )
        crowd = self.result["crowd"]
        self.assertEqual(crowd["families"], 8)
        self.assertEqual(crowd["methods"]["intermediate"]["exact"]["ci95"], [-1.0, -1.0])
        self.assertEqual(crowd["route"]["complete"]["delta"], -1.0)
        self.assertEqual(crowd["route"]["eligible"]["decreased"], 8)

    def test_no_private_predictions_or_addresses(self):
        def visit(node):
            if type(node) is dict:
                self.assertTrue(
                    set(node).isdisjoint({"ids", "address", "answers", "predictions", "prefix"})
                )
                for value in node.values():
                    visit(value)
            elif type(node) is list:
                self.assertEqual(len(node), 2)  # Scalar confidence intervals only.
                self.assertTrue(-1.000001 <= node[0] <= node[1] <= 1.000001)

        visit(self.result)
        self.assertEqual(self.result, json.loads(json.dumps(self.result, allow_nan=False)))

    def test_schema_fails_before_reading_labels(self):
        original = self.records[0]
        bad_records = [
            dict(original, address=v)
            for v in ([1, 1], [0, -1], [0, 1021], [1, False], [0], [1, 2.0], (3, 4))
        ] + [dict(original, eligible=1), dict(original, predictions={}), dict(original, secret=1)]
        for field, values in (
            ("confidence", [None, True, 1, 0.0, -0.1, float("inf"), float("nan"), 1.1, 1e-9]),
            (
                "ids",
                [
                    [0, 1, 2],
                    [0, 1, 2, 3, 4],
                    [0, 1, 2, 248070],
                    [0, 1, 2, -1],
                    [0, 1, 2, False],
                    [0, 1, 2, np.int64(1)],
                ],
            ),
        ):
            for value in values:
                bad = copy.deepcopy(original)
                bad["predictions"]["actual"][field] = value
                bad_records.append(bad)
        with patch.object(panel, "cases", side_effect=AssertionError("labels read too early")):
            for bad in bad_records:
                with self.assertRaises(ValueError):
                    score.aggregate(self.records[:-1] + [bad])
            for malformed in (tuple(self.records), self.records[:-1], self.records * 2):
                with self.assertRaises(ValueError):
                    score.aggregate(malformed)

    def test_inconsistent_gate_or_reversal(self):
        bad = copy.deepcopy(self.records)
        first = bad[0]
        first["eligible"] = False
        first["predictions"] = {name: first["predictions"]["actual"] for name in score.MODES}
        with self.assertRaisesRegex(ValueError, "eligibility"):
            score.aggregate(bad)
        first["predictions"]["reversed"] = dict(first["predictions"]["actual"], confidence=0.5)
        with self.assertRaisesRegex(ValueError, "vetoed"):
            score.aggregate(bad)

    def test_no_support_and_no_activation_are_undefined(self):
        unusable = dict(
            address=[0, 1], eligible=False, predictions={m: predict([0] * 4) for m in score.MODES}
        )
        results = score.aggregate([unusable] * 240)
        for method in results["primary"]["methods"].values():
            self.assertEqual(method["exact_both"], 0)
            self.assertIsNone(method["given_complete"]["rate"])
            self.assertIsNone(method["given_eligible"]["rate"])
        self.assertEqual(results["conditions"]["main"]["queries"], 128)

    def test_pair_order_and_distractors_are_separate_from_correctness(self):
        prefix, label = next(panel.cases())
        swapped = [label.reply, label.anchor]
        self.assertEqual(score._cue(prefix, swapped), ())
        prediction = {mode: predict(label.payload) for mode in score.MODES}
        trial = score._freeze(dict(address=swapped, eligible=False, predictions=prediction))
        wrong = score._freeze(
            dict(
                address=[label.foil_page, label.conflict_page],
                eligible=False,
                predictions=prediction,
            )
        )
        result = score._summary([score._Row(trial, label), score._Row(wrong, label)])
        self.assertEqual((result["complete"], result["ordered"]), (1, 0))
        self.assertEqual((result["foil_page_selected"], result["conflict_page_selected"]), (1, 1))
        # Vocabulary generation can succeed even without both source pages.
        self.assertEqual(result["methods"]["actual"]["exact"], 2)
        self.assertEqual(result["methods"]["actual"]["given_complete"]["count"], 1)
        self.assertIsNone(result["methods"]["actual"]["given_eligible_complete"]["rate"])
