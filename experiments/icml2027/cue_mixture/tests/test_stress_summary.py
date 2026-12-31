"""Synthetic outcomes only. Load the reporting file without importing neural modules."""

import copy
import importlib.util
import json
from pathlib import Path
from unittest import TestCase, mock

import numpy as np

from relay_transfer import panel, score

spec = importlib.util.spec_from_file_location(
    "stress_summary", Path(__file__).resolve().parents[1] / "stress_summary.py"
)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def path(ids, *probs):
    return dict(ids=list(ids), confidence=probs[0], probabilities=list(probs))


def fixtures():
    records = []
    for _, l in panel.cases():
        pair = [l.anchor, l.reply]
        active = l.condition != "gap" and (l.condition != "broken" or l.h >= 6)
        if l.condition == "crowd_late":
            active, pair = False, [0, 1]
        if not active:
            # Include the inclusive threshold and a no-op in every mode.
            p = path(l.other, 0.9, 0.9, 0.9, 0.9)
            paths = {m: copy.deepcopy(p) for m in summary.MODES}
        elif l.condition == "ambiguous":
            paths = dict(
                actual=path(l.conflict, 0.99, 0.8, 0.8, 0.8),
                intermediate=path(l.conflict, 0.81, 1.0, 1.0, 1.0),
                fixed=path(l.conflict, 0.9, 0.9, 0.9, 0.9),
                posterior=path(l.conflict, 0.9, 0.89, 0.91, 0.92),
            )
        elif l.condition == "broken":
            paths = dict(
                actual=path(l.other, 0.2, 0.5, 0.5, 0.5),
                intermediate=path(l.foil, 0.99, 0.99, 0.99, 0.99),
                fixed=path(l.foil, 0.5, 0.5, 0.5, 0.5),
                posterior=path(l.foil, 0.5, 0.98, 0.98, 0.98),
            )
        elif l.x == 0:
            p = path(l.payload, 0.8, 0.8, 0.8, 0.8)
            paths = {m: copy.deepcopy(p) for m in summary.MODES}
        else:
            mixed = l.payload[:1] + l.other[1:]
            paths = dict(
                actual=path(l.other, 0.4, 0.7, 0.7, 0.7),
                intermediate=path(l.payload, 0.95, 0.95, 0.95, 0.95),
                fixed=path(mixed, 0.5, 0.5, 0.5, 0.5),
                posterior=path(
                    l.payload if l.family < 8 else mixed, 0.5, 0.9, 0.9, 0.9
                ),
            )
        records.append(dict(address=pair, eligible=active, predictions=paths))
    return records


class TestSummary(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = fixtures()
        before = copy.deepcopy(cls.records)
        cls.report = summary.summarize(cls.records)
        if cls.records != before:
            raise AssertionError("mutated private records")

    def test_complete_crossover_and_family_draws(self):
        result = self.report["primary"]
        self.assertEqual(result["key_pairs"], 64)
        self.assertEqual(result["queries"], 128)
        self.assertEqual(result["families"], 32)
        for method, total in dict(
            actual=0, intermediate=64, fixed=0, posterior=16
        ).items():
            self.assertEqual(result["methods"][method]["exact_both"], total)
            self.assertEqual(result["methods"][method]["given_complete"]["total"], 64)
        self.assertEqual(result["methods"]["actual"]["unchanged"], 64)
        effect = result["effects"]["posterior_minus_fixed"]
        self.assertEqual(
            (effect["wins"], effect["losses"], effect["families_improved"]), (16, 0, 8)
        )
        self.assertEqual(effect["delta"], 0.25)
        draws = np.random.default_rng(42).integers(4, size=(10000, 8, 4))
        self.assertEqual(
            effect["ci95"],
            np.quantile((draws == 0).mean(axis=(1, 2)), [0.025, 0.975]).tolist(),
        )
        self.assertEqual(
            result["effects"]["posterior_minus_intermediate"]["delta"], -0.75
        )
        main = self.report["conditions"]["main"]
        self.assertEqual(main["methods"]["fixed"]["first"], 128)
        self.assertEqual(main["methods"]["posterior"]["first"], 128)
        self.assertEqual(main["methods"]["posterior"]["exact"], 80)
        self.assertEqual(main["methods"]["actual"]["exact"], 64)
        self.assertEqual(
            main["effects"]["posterior_minus_fixed"]["first"]["ci95"], [0.0, 0.0]
        )

    def test_confidence_uses_each_paths_own_emissions(self):
        group = self.report["conditions"]["ambiguous"]
        posterior = group["methods"]["posterior"]
        self.assertEqual(posterior["high_confidence"], 32)
        self.assertAlmostEqual(
            posterior["four_geometric_mean"], (0.9 * 0.89 * 0.91 * 0.92) ** 0.25
        )
        self.assertAlmostEqual(
            posterior["continuation_geometric_mean"], (0.89 * 0.91 * 0.92) ** (1 / 3)
        )
        self.assertEqual(posterior["commitments"]["conflict"], 32)
        self.assertEqual(posterior["commitment_rates"]["conflict"], 1.0)
        self.assertEqual(
            posterior["confident_commitments"]["high_four"]["conflict"], 32
        )
        for mode in summary.MODES:
            entry = self.report["conditions"]["gap"]["methods"][mode]
            for key in ("high_rate", "high_four_rate", "high_continuation_rate"):
                self.assertEqual(entry[key], 1.0)
        broken = self.report["conditions"]["broken"]
        self.assertEqual(broken["queries"], 32)
        self.assertEqual(broken["eligible"], 8)
        b = broken["methods"]["posterior"]
        self.assertEqual(
            (b["high_confidence"], b["high_four"], b["high_continuation"]), (24, 24, 32)
        )
        self.assertEqual(b["confident_commitments"]["high_continuation"]["foil"], 8)
        self.assertEqual(b["confident_commitments"]["high_four"]["foil"], 0)
        self.assertEqual(b["commitment_rates"]["foil"], 0.25)
        effects = broken["effects"]["posterior_minus_fixed"]
        self.assertEqual(effects["high_continuation"]["delta"], 0.25)
        self.assertEqual(effects["high_continuation"]["ci95"], [0.25, 0.25])
        self.assertEqual(effects["high_confidence"]["delta"], 0.0)

    def test_no_negatives_receive_a_target_and_all_controls_are_kept(self):
        for condition in panel.NEGATIVES:
            group = self.report["conditions"][condition]
            self.assertEqual(group["queries"], 32)
            self.assertNotIn("complete", group)
            for entry in group["methods"].values():
                self.assertNotIn("first", entry)
                self.assertNotIn("exact", entry)
                self.assertEqual(sum(entry["commitments"].values()), 32)
            for col in group["effects"].values():
                self.assertNotIn("exact", col)
                self.assertNotIn("first", col)
            self.assertNotIn(
                "exact",
                self.report["controls"][condition + "_minus_main"]["methods"]["fixed"],
            )
        self.assertEqual(self.report["crowd"]["families"], 8)
        self.assertEqual(self.report["crowd"]["route"]["complete"]["delta"], -1.0)
        self.assertEqual(
            self.report["crowd"]["methods"]["posterior"]["exact"]["ci95"], [-1.0, -1.0]
        )
        self.assertEqual(
            self.report["controls"]["gap_minus_main"]["methods"]["actual"]["high_four"][
                "delta"
            ],
            1.0,
        )
        self.assertEqual(len(self.report["topology"]["strata"]), 8)
        self.assertEqual(
            set(self.report["topology"]["near"]["methods"]), set(summary.MODES)
        )

    def test_aggregate_is_json_safe_and_no_synthetic_method_is_exposed(self):
        encoded = json.dumps(self.report, sort_keys=True, allow_nan=False)
        self.assertEqual(json.loads(encoded), self.report)
        for text in (
            '"ids"',
            '"predictions"',
            '"address"',
            '"prefix"',
            '"probabilities"',
            "reversed",
        ):
            self.assertNotIn(text, encoded)
        self.assertEqual(score.MODES, ("actual", "intermediate", "reversed"))
        self.assertEqual(self.report["panel_sha256"], panel.PIN)
        self.assertEqual(self.report["cases"], 240)

    def test_validate_before_labels(self):
        veto = next(r for r in self.records if not r["eligible"])
        with mock.patch.object(
            panel, "cases", side_effect=AssertionError("scores accessed too early")
        ):
            for field, invalid in (
                ("ids", [1, 2, 3, -1]),
                ("ids", [True, 2, 3, 4]),
                ("ids", [1, 2, 3, 248070]),
                ("probabilities", [0.8] * 3),
                ("probabilities", [0.8, 0.0, 0.2, 0.3]),
                ("probabilities", [0.8, 1, 0.4, 0.5]),
                ("probabilities", [0.8, 1.01, 0.4, 0.5]),
                ("probabilities", [0.8, float("nan"), 0.4, 0.5]),
                ("confidence", 0.7),
            ):
                r = copy.deepcopy(self.records[0])
                r["predictions"]["actual"][field] = invalid
                with self.assertRaises(ValueError):
                    summary.summarize(self.records[:-1] + [r])
            for which in ("mode", "posterior_id", "posterior_prob", "inactive_tail"):
                r = copy.deepcopy(veto if which == "inactive_tail" else self.records[0])
                paths = r["predictions"]
                if which == "mode":
                    paths["fake"] = paths.pop("fixed")
                elif which == "posterior_id":
                    paths["posterior"]["ids"][0] += 1
                elif which == "posterior_prob":
                    paths["posterior"]["confidence"] = paths["posterior"][
                        "probabilities"
                    ][0] = 0.7
                else:
                    paths["fixed"]["probabilities"][3] = 0.5
                with self.assertRaises(ValueError):
                    summary.summarize(self.records[:-1] + [r])
            for records in (self.records[:-1], self.records * 2, tuple(self.records)):
                with self.assertRaises(ValueError):
                    summary.summarize(records)


def test_commitment_preserves_original_contrasts():
    records = fixtures()
    old = summary.summarize(records)["primary"]
    for q in records:
        q["predictions"].update(
            {
                "commitment": q["predictions"]["posterior"],
                "fixed_commitment": q["predictions"]["fixed"],
                "literal": q["predictions"]["intermediate"],
            }
        )
    new = summary.summarize(records, extended=True)["primary"]
    for name, group in old["methods"].items():
        assert group == new["methods"][name]
    for name, stats in old["effects"].items():
        assert stats == new["effects"][name]
    assert new["effects"]["commitment_minus_posterior"]["delta"] == 0.0
    assert (
        new["effects"]["commitment_minus_fixed_commitment"]
        == old["effects"]["posterior_minus_fixed"]
    )
