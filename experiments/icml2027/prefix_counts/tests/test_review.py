"""Aggregate mutation tests, independent of the training files."""

from copy import deepcopy
import unittest
from prefix_counts import review as r


class Proof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = r.load()

    def test_reconcile(self):
        result = r.check(self.report)
        self.assertIs(result["consider_neural_check"], self.report["consider_neural_check"])

    def test_metadata(self):
        for key, value in (
            ("eligible_for_nomination", True),
            ("width", 4096),
            ("neural_checkpoint", True),
            ("split", "development"),
        ):
            altered = deepcopy(self.report)
            altered["source"][key] = value
            with self.assertRaises(ValueError):
                r.check(altered)

    def test_fit_is_immutable(self):
        altered = deepcopy(self.report)
        altered["fit"]["metrics"]["shuffle_1"]["all"] += 0.01
        with self.assertRaisesRegex(ValueError, "reproduce"):
            r.check(altered)

    def test_arm_inventory(self):
        for path in (
            ("ordinary", "tokens"),
            ("ordinary", "active"),
            ("ordinary", "seed"),
            ("ordinary", "scores", "counts", "active"),
            ("ordinary", "scores", "shuffle", "all"),
            ("ordinary", "paired", "native", "change"),
            ("linked", "tasks", "math", "scores", "native", "exact"),
            ("linked", "first", "scores", "native", "accepted_wrong"),
            ("linked", "all", "vs_native", "counts", "wins"),
            ("linked", "all", "scores", "counts", "complete"),
            ("linked", "labels"),
        ):
            altered = deepcopy(self.report)
            obj = altered
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                r.check(altered)

    def test_decision(self):
        altered = deepcopy(self.report)
        altered["consider_neural_check"] = not altered["consider_neural_check"]
        with self.assertRaisesRegex(ValueError, "decision"):
            r.check(altered)

    def test_intervals(self):
        altered = deepcopy(self.report)
        altered["ordinary"]["paired"]["shuffle"]["interval95"] = [3, 2]
        with self.assertRaisesRegex(ValueError, "row evidence"):
            r.check(altered)
