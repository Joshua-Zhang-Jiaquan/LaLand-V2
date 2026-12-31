"""Tamper checks for the end-of-65K paper tables and linked records."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import reach_records as r


class ReachTest(TestCase):
    def test_render_and_table_values(self):
        text = r.render(r.load())
        self.assertEqual(text, r.TEX.read_text())
        for cell in (
            "3.78672",
            "+0.01803",
            "0.56448",
            "35/40",
            "-0.02167",
            "+0.00383",
            "+0.00498",
            "1.34122",
            "89.873",
        ):
            self.assertIn(cell, text)
        self.assertEqual(text.count(r"\begin{table}"), 2)

    def test_bad_source_pin_and_alias(self):
        with patch.dict(r.SOURCES, {r.W: "0" * 64}), self.assertRaises(ValueError):
            r.load()
        with TemporaryDirectory() as td:
            path = Path(td) / r.W
            path.parent.mkdir(parents=True)
            path.symlink_to(r.BASE / r.W)
            with patch.object(r, "BASE", Path(td)), self.assertRaises(ValueError):
                r.load()

    def test_reject_changed_text(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "reach.tex"
            p.write_text(r.TEX.read_text().replace("35/40", "36/40", 1))
            with patch.object(r, "TEX", p), self.assertRaises(ValueError):
                r.verify()

    def test_reject_record_mismatch(self):
        edits = [
            (r.W, ("results", "injected", "arms", "H1", "all", "latest"), 34),
            (r.W, ("results", "ordinary", "metrics", "nll", "F2_gain", "mean"), 0),
            (r.D, ("sources", "end", "readers", "H2", "boundary"), "wrong"),
            (r.Q, ("readers", "F2", "native", "base", "mean"), 0.6),
            (
                r.R,
                ("results", "metric", "nll", "all", "F2", "final_context", "mean"),
                0.1,
            ),
            (r.T, ("results", "F", "credited_hours", "later_weight"), 0.5),
            (r.T, ("results", "H", "trainer_hours", "positive_both_observed"), True),
            (
                r.C,
                (
                    "results",
                    0,
                    "comparisons",
                    "scores",
                    "neural65",
                    "posterior_length",
                    "positives",
                ),
                16,
            ),
            (
                r.C,
                (
                    "results",
                    0,
                    "comparisons",
                    "scores",
                    "neural65",
                    "remaining",
                    "mean",
                ),
                0.1,
            ),
            (r.S, ("binding", "split"), "development"),
            (r.S, ("results", "zero_control", "targets_different"), 1),
            (r.S, ("results", "effects", "all", "linear", "by_domain", "math"), 0.001),
            (r.P, ("endpoints", 0, "archive", "binding", "source_receipt"), "wrong"),
        ]
        for file, path, new in edits:
            d = r.load()
            with self.subTest(file=file, path=path):
                target = d[file]
                for key in path[:-1]:
                    target = target[key]
                self.assertNotEqual(target[path[-1]], new)
                target[path[-1]] = new
                with self.assertRaises(ValueError):
                    r.render(d)
