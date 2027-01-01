"""Public replay checks. No private family data under test."""

import copy
import unittest
from answer_assignment import additive_report as ar


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actual = ar.sums.read(
            ar.HERE / "additive_results.json",
            "11b3a3f3a2d301fe3ca17d6552b19e50f0379aca6d3e4c277537a46f0a07a70e",
        )

    def test_all(self):
        self.assertIn("held", "\n".join(ar.render(self.actual)))

    def test_invalid(self):
        for path, value in [
            (("readers", "F1", "all", "live", "live_digit_nll"), 0.0),
            (("readers", "F1", "english", "live", "held_kl"), 0.0),
            (("readers", "F2", "chinese", "live", "projected_assignment_credit"), True),
            (("paired", "F1", "live", "held", "digit_nll", 0), 1.0),
            (("paired", "F2", "live", "projected", "digit_credit", 1), -1.5),
            (("paired", "F2", "live", "held", "digit_credit", 2), float("nan")),
            (("assignment",), "b" * 64),
        ]:
            with self.subTest(path=path):
                example = copy.deepcopy(self.actual)
                target = example
                for k in path[:-1]:
                    target = target[k]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    ar.audit(example)


if __name__ == "__main__":
    unittest.main()
