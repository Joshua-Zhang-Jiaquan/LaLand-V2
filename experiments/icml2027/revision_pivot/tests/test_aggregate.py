"""Known outcomes over generated miniature vocabularies and real panel shapes."""

import copy
import json
import unittest
from itertools import product

import numpy as np

from revision_pivot import aggregate, panel
from revision_pivot.tests.test_panel import fixture


def reports():
    results = {"H1": [], "F2": []}
    for d, (language, doc) in enumerate(product(("english", "chinese"), (23, 27, 31, 35))):
        source = fixture(language, doc)
        base = panel.original(*source)
        first, second = panel.build(*source)
        for model in results:
            doc_rows = []
            for j, current in enumerate(first.labels):
                row = dict(
                    band=current.band,
                    pivot_original_latest=current.pivot_original_latest,
                    first=(j == 0),
                    pivot_newer_world=int(current.pivot == current.earlier),
                )
                for prompt in ("intact", "moved"):
                    states = []
                    for world in (base, first, second):
                        label = world.labels[j]
                        # Entire documents deliberately correlate for the bootstrap.
                        follow = d not in (3, 7) if model == "H1" else d in (1, 2, 3, 4)
                        answer = label.answer if follow or world.index == -1 else label.old
                        if prompt == "moved":
                            answer = label.announcement
                        pages = panel.canonical(
                            panel.prefix(world, j), [label.earlier, label.later]
                        )
                        miss = (
                            (world.index == 0 and j < d)
                            or (world.index == -1 and j == 15)
                            or (world.index == 1 and prompt == "moved" and j == 10)
                        )
                        states.append(
                            dict(
                                later=int(answer == label.answer),
                                earlier=int(answer == label.old),
                                complete=int(not miss),
                                pages=[0, 1] if miss else list(pages),
                                prediction=list(answer),
                            )
                        )
                    row[prompt] = states
                doc_rows.append(row)
            results[model].append(dict(meta=source[0], rows=doc_rows))
    return results


class TestAggregate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = reports()
        saved = copy.deepcopy(cls.records)
        cls.report = aggregate.summarize(cls.records)
        if saved != cls.records:
            raise AssertionError("changed input data")

    def test_primary_and_whole_document_resampling(self):
        r = self.report["primary"]
        self.assertEqual(r["n"], 128)
        self.assertEqual((r["H1"]["count"], r["F2"]["count"]), (96, 64))
        self.assertEqual((r["wins"], r["losses"]), (48, 16))
        self.assertEqual(r["delta"], 0.25)
        # Direct index resampling, independent of the scorer's document weights.
        draws = np.random.default_rng(42).integers(4, size=(10000, 2, 4))
        draws[:, 1] += 4
        difference = np.array([1, 0, 0, -1, 0, 1, 1, 0])
        raw = difference[draws].mean(axis=(1, 2))
        self.assertEqual(r["ci95"], np.quantile(raw, [0.025, 0.975]).tolist())
        n = 16 - np.arange(8)
        supported = r["given_complete"]
        rate = (n * difference)[draws].sum((1, 2)) / n[draws].sum((1, 2))
        self.assertEqual(supported["n"], 100)
        self.assertEqual(supported["delta"], sum(n * difference) / sum(n))
        self.assertEqual(supported["ci95"], np.quantile(rate, [0.025, 0.975]).tolist())
        self.assertEqual(self.report["slices"]["first"]["intact"]["n"], 8)
        for k in (
            "early",
            "late",
            "english",
            "chinese",
            "pivot_original_latest",
            "pivot_original_stale",
        ):
            self.assertEqual(self.report["slices"][k]["intact"]["n"], 64)
        self.assertEqual(self.report["slices"]["english"]["intact"]["delta"], 0.0)
        self.assertEqual(self.report["slices"]["chinese"]["intact"]["delta"], 0.5)

    def test_original_repetition_and_pivot_choice(self):
        for model, rate in (("H1", 0.75), ("F2", 0.5)):
            real = self.report["models"][model]["intact"]
            displaced = self.report["models"][model]["moved"]
            self.assertEqual(real["base"]["later"], 128)
            self.assertEqual(real["world0"]["complete"], 100)
            self.assertEqual(real["world1"]["complete"], 128)
            self.assertEqual(real["both_later"], 128 * rate)
            self.assertEqual(real["both_earlier"], 128 * (1 - rate))
            self.assertEqual(real["unchanged"], 0)
            self.assertEqual(real["pivot_choice"]["when_newer"]["rate"], rate)
            self.assertEqual(real["pivot_choice"]["when_older"]["rate"], 1 - rate)
            self.assertEqual(real["pivot_choice"]["newer_minus_older"]["delta"], 2 * rate - 1)
            self.assertEqual(real["mean_minus_original"]["delta"], rate - 1)
            self.assertEqual(real["mean_minus_original"]["treatment_rate"], rate)
            self.assertEqual(real["mean_minus_original"]["reference_rate"], 1.0)
            self.assertEqual(real["mean_minus_original"]["given_complete"]["n"], 92)
            self.assertEqual(displaced["mean_minus_original"]["delta"], -0.5)
            self.assertEqual(displaced["world0"]["later"], 64)
            self.assertEqual(displaced["world1"]["earlier"], 64)
            self.assertEqual(displaced["unchanged"], 128)
            self.assertEqual(displaced["both_later"], 0)
            self.assertEqual(displaced["pivot_choice"]["newer_minus_older"]["delta"], 0)
            prompt = self.report["prompt"][model]
            self.assertEqual(prompt["moved_minus_intact"]["delta"], -rate)
            self.assertEqual(prompt["given_complete"]["n"], 92)
        routing = self.report["prompt"]["routing"]["world1"]
        self.assertEqual((routing["changed"], routing["lost"], routing["gained"]), (8, 8, 0))

    def test_neither_and_no_support(self):
        records = copy.deepcopy(self.records)
        for docs in records.values():
            for doc in docs:
                for row in doc["rows"]:
                    for p in ("intact", "moved"):
                        for item in row[p]:
                            item.update(complete=0, pages=[0, 1])
        records["H1"][0]["rows"][0]["intact"][1].update(later=0, earlier=0, prediction=[99] * 4)
        out = aggregate.summarize(records)
        self.assertEqual(out["primary"]["H1"]["count"], 95)
        self.assertEqual(out["models"]["H1"]["intact"]["world0"]["neither"], 1)
        for measure in (out["primary"]["given_complete"], out["prompt"]["F2"]["given_complete"]):
            self.assertEqual(measure["n"], 0)
            self.assertIsNone(measure["delta"])
            self.assertIsNone(measure["ci95"])
            self.assertEqual(measure["defined_draws"], 0)
        json.dumps(out, allow_nan=False)

    def test_zero_denominator_draws(self):
        records = copy.deepcopy(self.records)
        for docs in records.values():
            for doc in docs[1:]:
                for row in doc["rows"]:
                    for item in row["intact"][1:]:
                        item.update(complete=0, pages=[0, 1])
        supported = aggregate.summarize(records)["primary"]["given_complete"]
        draws = np.random.default_rng(42).integers(4, size=(10000, 2, 4))
        defined = (draws[:, 0] == 0).any(-1).sum()
        self.assertEqual(supported["defined_draws"], defined)
        self.assertEqual(supported["n"], 16)
        self.assertEqual(supported["ci95"], [1.0, 1.0])

    def test_serialized_summary_and_precision(self):
        encoded = json.dumps(self.report, allow_nan=False, sort_keys=True, separators=(",", ":"))
        restored = json.loads(encoded)
        self.assertEqual(restored, self.report)
        self.assertEqual(restored["primary"]["given_complete"]["delta"], 0.24)
        self.assertNotIn('"prediction"', encoded)
        self.assertNotIn('"pages"', encoded)
        self.assertNotIn('"fingerprint"', encoded)
        self.assertNotIn('"meta"', encoded)

    def test_reject_inconsistent_records(self):
        for fault in (
            "shape",
            "order",
            "metadata",
            "assignment",
            "gate",
            "count",
            "range",
            "query",
            "support",
            "rank",
            "value",
        ):
            records = copy.deepcopy(self.records)
            row = records["F2"][0]["rows"][0]
            cell = row["intact"][1]
            if fault == "shape":
                row["moved"].pop()
            elif fault == "order":
                records["H1"].reverse()
            elif fault == "metadata":
                records["F2"][0]["meta"] = dict(records["F2"][0]["meta"], fingerprint="changed")
            elif fault == "assignment":
                row["pivot_original_latest"] = not row["pivot_original_latest"]
            elif fault == "gate":
                cell["complete"] = True
            elif fault == "count":
                cell.update(later=1, earlier=1)
            elif fault == "range":
                cell["prediction"][0] = panel.VOCAB
            elif fault == "query":
                cell["pages"] = [0, 901]
            elif fault == "support":
                cell["complete"] = 0
            elif fault == "rank":
                for docs in records.values():
                    docs[0]["rows"][0]["intact"][1]["pages"].reverse()
            else:
                cell["prediction"][0] += 1
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                aggregate.summarize(records)
