"""Generated corruptions of the public appendix inputs and reconstructed table."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import reranker_records as r
from verify import inventory


class RerankerRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.load()

    def reject(self, path, value):
        d = deepcopy(self.data)
        row = d
        for key in path[:-1]:
            row = row[key]
        row[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            r.render(d)

    def test_reconstruction(self):
        text = r.render(self.data)
        self.assertEqual(inventory(text), (1, 7))
        self.assertNotRegex(text, r"@[A-Z_]+@|github\.com|LaLand|Relay|;|\x1b")
        self.assertEqual(text, r.render(r.load()))
        for phrase in (r"\label{app:reranker}", r"\label{tab:reranker}", "2.886564",
                       "7,851", "1,168", "49,152", "32 passes", "20,000",
                       "S & 2.963880 & 7,586", "R & 2.957583 & 7,568",
                       "X & 2.640240 & 8,252", "-0.246324", "O & 2.891168 & 7,839",
                       "F & 2.892202 & 7,853", "A & 3.225066 & 7,072", "B & 2.906249 & 7,845",
                       r"+0.004605\,[+0.001460, +0.007750]", r"+0.073\,[-0.230, +0.376]",
                       r"94.04\%", "12 correct", "0.338503", "0.019686", "0.005638",
                       "13,019", "1,037", "0.191778", "0.100926",
                       r"+0.090852\,[+0.038133, +0.143572]", "40 loss and hit",
                       "158.3", "6,230.0", "39.35", "exclude input loading and the neural pass"):
            self.assertIn(phrase, text)
        r.verify()
        with patch.object(r, "TEX") as output:
            output.read_bytes.return_value = text.replace("94.04", "94.05").encode()
            with self.assertRaises(ValueError):
                r.verify()

    def test_fit_and_identity(self):
        self.assertEqual(len(r.SOURCES), 10)
        for key in r.SOURCES:
            with self.subTest(key=key), patch.dict(r.SOURCES, {key: "0" * 64}):
                with self.assertRaises(ValueError):
                    r.load()
        self.reject((r.REG, "heads", "once"), self.data[r.REG]["heads"]["update"])
        self.reject((r.REG, "modes", "once", 31, "step"), 1535)
        self.reject((r.VALID, "binding", "order"), "192:239")
        self.reject((r.RESULT, "binding", "prior", "step"), 4096)
        self.reject((r.RESULT, "work", "max_width"), 80)
        self.reject((r.GROUPS, "binding", "model"), "0" * 64)
        self.reject((r.GROUPS, "panel_digest"), "0" * 64)
        self.reject((r.GROUPS, "linked_targets"), "0" * 64)

    def test_contrasts(self):
        comparison = (r.RESULT, "comparison")
        self.reject(comparison + ("readers", "X", "hits"), 0)
        self.reject(comparison + ("readers", "O", "domains", "math", "nll"), float("nan"))
        self.reject(comparison + ("loss", "effects", 4, "mean"), -.004605)
        self.reject(comparison + ("loss", "effects", 4, "simultaneous", 0), .001)
        self.reject(comparison + ("hit", "effects", 6, "transitions", "losses"), -5)
        self.reject(comparison + ("decisions", "refresh_priority"), True)
        self.reject(comparison + ("material", "F->U"), True)
        self.reject((r.RESULT, "independent", "loss", "critical"), 1.96)

    def test_coverage(self):
        pooled = (r.GROUPS, "groups", "pooled", "R")
        self.reject(pooled + ("both", "count"), 13018)
        self.reject(pooled + ("context_only", "sketch_listed"), 1)
        self.reject(pooled + ("context_only", "loss_contribution"), .100926)
        self.reject(pooled + ("neither", "fixed"), 1)
        self.reject((r.GROUPS, "bands", "decision", "priority"), "coverage")
        self.reject((r.GROUPS, "bands", "effects", 0, "sd"), 0.)
        self.reject((r.COUNTS,), self.data[r.COUNTS].replace("13,019", "12,874"))
        self.reject((r.BANDS,), self.data[r.BANDS].replace("0.090852", "0.090853"))

    def test_clock_scope(self):
        clock = (r.GROUPS, "clocks", "clocks", "process")
        self.reject(clock + ("all", "ratio_of_totals"), 38.382261)
        self.reject(clock + ("all", "C", "mean_us_per_token"), .158307)
        self.reject(clock + ("order", "C_first", "documents"), 31)
        self.reject(clock + ("domains", "QA", "X", "total_seconds"), 0.)
        self.reject((r.TIMING,), self.data[r.TIMING].replace("39.354161", "39.128868"))
