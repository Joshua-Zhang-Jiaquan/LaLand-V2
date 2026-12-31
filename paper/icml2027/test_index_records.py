from copy import deepcopy
from unittest import TestCase
import index_records as r


class Guarded(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = r.load()

    def test_insert(self):
        self.assertEqual(r.render(self.records), r.TEX.read_text())
        self.assertIn("71.7", r.TEX.read_text())
        self.assertIn("44 &", r.TEX.read_text())

    def test_mutations(self):
        for keys in [
            (r.C, "minimum_distance"),
            (r.D, "cache_131"),
            (r.S, "parent"),
            (r.G, "parent"),
            (r.G, "results", 1, "decision", "joint"),
            (r.G, "excess_bound_nats"),
            (r.R, "parent"),
            (
                r.G,
                "results",
                1,
                "comparisons",
                "scores",
                "neural65",
                "over_buffer",
                "mean",
            ),
            (
                r.D,
                "results",
                1,
                "comparisons",
                "full_recipient_risk",
                "neural65",
                "mean_increase",
            ),
            (r.R, "results", 1, "scores", "neural65", "guarded", "regressions"),
            (r.R, "results", 1, "scores", "neural65", "full_budget", "mean"),
            (
                r.R,
                "results",
                1,
                "scores",
                "neural131",
                "guarded",
                "max_positive_increase",
            ),
            (
                r.R,
                "results",
                1,
                "scores",
                "neural65",
                "guarded",
                "mean_positive_increase",
            ),
        ]:
            with self.subTest(keys=keys):
                data = deepcopy(self.records)
                cur = data
                for k in keys[:-1]:
                    cur = cur[k]
                last = keys[-1]
                before = cur[last]
                cur[last] = (
                    False
                    if type(before) is bool
                    else ("0" * 64 if type(before) is str else before + 1)
                )
                with self.assertRaises(ValueError):
                    r.render(data)
