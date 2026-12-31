"""Only public CPU summaries, including negative checks with unchanged marginals."""

from copy import deepcopy
from statistics import median
import unittest
from unittest.mock import patch

import serving_records as paper
from serving_records import F, I, N, P


class Serving(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = paper.load()

    def rejects(self, path, value):
        data = deepcopy(self.records)
        item = data
        for key in path[:-1]:
            item = item[key]
        item[path[-1]] = value
        with self.assertRaises(ValueError):
            paper.render(data)

    def test_render(self):
        paper.verify()
        text = paper.TEX.read_text()
        self.assertEqual(text.count(r"\label{tab:serving}"), 1)
        self.assertEqual(
            text.split(r"\midrule")[1].split(r"\bottomrule")[0].count("\\\\"),
            7,
        )
        self.assertIn("Prepare & 63 & 1.007 & 1.360 & 0/0 & 0/0", text)
        self.assertIn("Prepare + append & 63 & 1.015 & 1.608 & 26/58 & 0/1", text)
        self.assertIn("Fixed on replica & 0 & 1.024 & 1.064 & 0/0 & 0/0", text)
        self.assertIn("Prepare + fixed & 63 & 1.017 & 1.402 & 0/0 & 0/0", text)
        self.assertIn("382.96 MiB", text)

    def test_pins_and_conditions(self):
        for key in self.records:
            with patch.dict(paper.SOURCES, {key: "0" * 64}), self.assertRaises(ValueError):
                paper.load()
            for field, value in (
                ("step", 11002),
                ("threads", True),
                ("split", "development"),
                ("checkpoint", "f" * 64),
            ):
                self.rejects((key, field), value)
        self.rejects((P, "parent"), "0" * 64)
        self.rejects((N, "inputs", "clean"), paper.PROMPTS["repeat"])

    def test_clock_and_warmups(self):
        self.rejects((I, "events", 1, 1, "witness"), "0" * 64)
        self.rejects((I, "observed", "D", "work", "block_kv_peak_bytes"), 0)
        for kind in (P, F):
            self.rejects((kind, "trials", 0, 0, "observed", "work", "commits"), 1)
            self.rejects((kind, "trials", 0, 1, "cpu", 2), True)
            self.rejects((kind, "trials", 2, 2, "wall", 0), 0)
            self.rejects((kind, "trials", 3, 0, "cpu", 1), 10)
            self.rejects((kind, "trials", 4, 0, "path"), "A")
            self.rejects((kind, "trials"), self.records[kind]["trials"][1:])
            updated = deepcopy(self.records)
            updated[kind]["trials"][0][2]["cpu"][0] += 1000000000
            self.assertEqual(paper.render(updated), paper.render(self.records))

    def test_pair_before_median(self):
        report = self.records[P]["report"]["cpu"]
        a, b = (report["median_ns"][key]["total"] for key in "AD")
        ratio = report["ratios"]["AD"]["total"]
        self.assertNotEqual(a / b, ratio["median"])
        self.assertEqual(median(ratio["values"]), ratio["median"])
        self.rejects((P, "report", "cpu", "ratios", "AD", "total", "median"), a / b)
        self.rejects((P, "report", "cpu", "ratios", "AD", "total", "values"), ratio["values"][::-1])

    def test_controlled_numerics(self):
        self.rejects((I, "numerics", "clean", "CD", "greedy_changes"), 0)
        self.rejects((N, "measurements", "clean", "queries", "scores", "different_logits"), 0)
        self.rejects((N, "measurements", "clean", "both", "candidate"), "0" * 64)
        self.rejects((N, "measurements", "repeat", "both", "scores", "max_logit"), 0.125)
        self.rejects((N, "measurements", "repeat", "both", "scores", "changed_decisions"), 1)
        self.rejects(
            (N, "measurements", "clean", "keys", "first"), {"body.13.qkv.output": 9, "equal": 55}
        )
        self.rejects((N, "measurements", "clean", "incremental", "first"), {"equal": 64})

    def test_dense_and_conversions(self):
        for kind in (P, F):
            self.rejects((kind, "audit", "clean", "BD", "traces", "D"), "0" * 64)
            self.rejects((kind, "audit", "clean", "BD", "common", "observed", "active"), 1)
            base = (kind, "audit", "repeat", "AC", "counts")
            self.rejects((*base, "A", "forward", "table_casts"), 63)
            self.rejects((*base, "A", "forward", "weight_cast_values"), 4211733890)
            self.rejects((*base, "C", "setup", "table_casts"), 0)
            self.rejects((*base, "C", "forward", "weight_cast_values"), 1)
            self.rejects((*base, "C", "layout", "additional_storage_bytes"), 401567111)

    def test_fixed_generation(self):
        self.rejects((F, "free", "clean", "D", "ids"), "0" * 64)
        self.rejects((F, "free", "repeat", "A", "queries"), 3)
        self.rejects((F, "free", "repeat", "D", "cursor"), 130879)
        self.rejects((F, "prior_shape"), paper.SOURCES[P])
        self.rejects(
            (F, "audit", "repeat", "BD", "traces"),
            self.records[P]["audit"]["repeat"]["BD"]["traces"],
        )
