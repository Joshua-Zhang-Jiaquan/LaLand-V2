from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import unittest

from boundary_snapshot.report import report
from stage_65 import verify, load
from stage_65.__main__ import render


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load()
        cls.bounds = report()

    def test_public_tables(self):
        f = StringIO()
        with redirect_stdout(f):
            render(*self.rows)
        self.assertIn("3.78672", f.getvalue())
        self.assertIn("−0.02167".replace("−", "-"), f.getvalue())
        self.assertIn("0.564480", f.getvalue())
        self.assertIn("33/40", f.getvalue())

    def test_reject_changes(self):
        for index, path, value in [
            (0, ["readers", "F1", "checkpoint"], "f" * 64),
            (0, ["results", "injected", "arms", "H2", "all", "latest"], 35),
            (0, ["results", "ordinary", "metrics", "nll", "F2_gain", "mean"], 0.3),
            (0, ["results", "constructed", "metrics", "nll", "H1_full", "mean"], 2.0),
            (1, ["gates", "F2"], "3" * 64),
            (1, ["steps"], [8834, 10882]),
            (1, ["results", "f2_positive_level_and_change"], True),
            (
                1,
                ["results", "metric", "nll", "all", "F1", "progress_short", "mean"],
                -0.1,
            ),
            (2, ["readers", "H1", "header", "identity", "step"], 8954),
            (2, ["readers", "H1", "gap", "base", "mean"], 0),
            (2, ["differences", "F1_minus_F2", "native", "base", "mean"], 0),
            (2, ["targets"], 65536),
        ]:
            with self.subTest(path=path):
                rows = deepcopy(self.rows)
                r = rows[index]
                for key in path[:-1]:
                    r = r[key]
                r[path[-1]] = value
                with self.assertRaises(ValueError):
                    verify(*rows, self.bounds)
