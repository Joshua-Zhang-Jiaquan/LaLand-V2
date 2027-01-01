"""Public replay and corruption controls for the two read diagnostics."""

from copy import deepcopy
from unittest import TestCase

import read_control_records as r
from verify import inventory


class ReadControls(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = r.load()

    def test_article(self):
        text = r.render(self.records)
        self.assertEqual(text, r.ARTICLE.read_text())
        self.assertEqual(inventory(text), (1, 6))
        self.assertIn(r"-0.000105\,[-0.000282,+0.000071]", text)
        self.assertIn("116 documents and hurt 140", text)
        self.assertIn("Original & 0.6950 & 0.0300", text)
        self.assertIn("Move apart & 0.6949 & 0.8560", text)
        self.assertIn("Unseen values & 0.6959 & 0.8562", text)
        self.assertIn(r"-0.1603\) & 0 & 0 & 0", text)

    def reject(self, path, value):
        data = deepcopy(self.records)
        parent = data
        for field in path[:-1]:
            parent = parent[field]
        parent[path[-1]] = value
        with self.assertRaises(ValueError):
            r.render(data)

    def test_trained_model_bindings(self):
        self.reject((r.FIXED, "header", "arm"), "H2")
        self.reject((r.WINDOW, "results", "ordinary", "cases"), "0" * 64)
        self.reject((r.BOUNDARY, "checkpoint"), "0" * 64)
        self.reject((r.FIXED, "drift", "short", "training_report"), 3.68)

    def test_intervention_sign_and_intervals(self):
        self.reject((r.FIXED, "summary", "gains", "long", "total", "mean"), 0.000105)
        self.reject((r.FIXED, "summary", "gains", "change", "total", "mean"), 0.)
        self.reject((r.FIXED, "summary", "gains", "long", "bias", "ci95"), [0., 0.1])

    def test_no_neural_training_or_unreported_misses(self):
        self.reject((r.PASS, "generated"), False)
        self.reject((r.ONCE, "panels", "binding", "both_pages"), 191)
        self.reject((r.PASS, "panels", "unseen", "both_pages"), 191)
        self.reject((r.PASS, "fitting", "heads", "aligned", "updates"), 1)
        self.reject((r.ONCE, "four"), "b" * 64)

    def test_equality_failures(self):
        self.reject((r.ONCE, "panels", "binding", "scores", "pair_drop_first", "nll"), 0.)
        self.reject((r.PASS, "panels", "split", "scores", "aligned", "correct"), 192)
        self.reject((r.PASS, "panels", "unseen", "contrasts", "add_minus_aligned", "mean"), 0.)
        self.reject((r.PASS, "panels", "distractors", "scores", "aligned", "nll"), 0.)
