"""Check the new appendix against public, question-free training counts."""

from copy import deepcopy
import unittest

import placement_records as p


class PlacementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = p.read()

    def mutate(self, action):
        rec = deepcopy(self.data)
        action(
            rec["signature_gate"],
            rec["position_control"]["results"],
            rec["placement_bound"]["results"],
        )
        with self.assertRaises(ValueError):
            p.build(rec)

    def test_original_and_displaced(self):
        x = p.placement(self.data["signature_gate"], self.data["position_control"]["results"])
        self.assertEqual((x["QUESTIONS"], x["ELIGIBLE"], x["ROWS"]), (16384, 3433, 796))
        self.assertEqual((x["WINS"], x["LOSSES"], x["NEITHER"]), (0, 2389, 1044))
        self.assertEqual(x["DROP"], "69.59")

    def test_typeset(self):
        text = p.verify()
        self.assertEqual(text.count(r"\begin{table}"), 1)
        self.assertEqual(text.count(r"\\"), 5)
        self.assertIn(r"3,806 / 6,866 & 55.43\%", text)
        self.assertIn(r"4,029 / 6,866 & 58.68\%", text)
        self.assertIn(r"4,545 / 13,732 & 33.10\%", text)
        self.assertIn(r"5,139 / 13,732 & 37.42\%", text)
        self.assertNotIn("github", text.lower())

    def test_pins(self):
        with self.assertRaises(ValueError):
            p.pinned(p.TEX, p.BASELINE)

    def test_study_scope(self):
        for name, key, value in (
            ("position_control", "split", "development"),
            ("position_control", "negative_control", "other"),
            ("position_control", "original", "0" * 64),
            ("placement_bound", "design", "0" * 64),
            ("placement_bound", "placement", "0" * 64),
            ("placement_bound", "training_only", False),
        ):
            with self.subTest(study=name, key=key), self.assertRaises(ValueError):
                rec = deepcopy(self.data)
                rec[name]["source"][key] = value
                p.build(rec)

    def test_baseline(self):
        self.mutate(lambda s, x, y: s["linked"]["all"]["accepted_correct"].update(lookup=5209))

    def test_acceptance_is_paired(self):
        # Keep the two marginal totals unchanged but swap one member in and out.
        self.mutate(
            lambda s, x, y: x["groups"]["two"]["total"]["contrast"]["lookup"].update(
                both=2388, win=1, loss=1, neither=1043
            )
        )

    def test_gain_direction(self):
        self.mutate(
            lambda s, x, y: x["groups"]["two"]["total"]["contrast"]["lookup_hit"].update(
                win=2389, loss=0
            )
        )

    def test_unconditional_denominator(self):
        self.mutate(lambda s, x, y: x["primary"].update(eligible=2389, change=-1))

    def test_no_repeat_hit(self):
        self.mutate(
            lambda s, x, y: x["groups"]["four"]["span"]["success_counts"]["target_hit"].update(
                multiple=1
            )
        )

    def test_no_later_recovery(self):
        self.mutate(
            lambda s, x, y: x["groups"]["four"]["total"]["views"][3].update(
                complete_hit=1, target_hit=1
            )
        )

    def test_population(self):
        self.mutate(lambda s, x, y: y["two"]["total"].update(views=13732))
        self.mutate(lambda s, x, y: y["four"]["first"].update(rows=796))

    def test_distinct_counts(self):
        self.mutate(
            lambda s, x, y: y["four"]["total"]["levels"]["raw"].update(
                distinct=[2837, 22, 30, 544]
            )
        )
        self.mutate(
            lambda s, x, y: y["four"]["total"]["levels"]["selected"].update(upper_count=4544)
        )

    def test_refinement(self):
        def swap(s, x, y):
            # Marginal histograms remain valid, but deleting IDs cannot split a class.
            for cuts in y.values():
                for row in cuts.values():
                    levels = row["levels"]
                    levels["raw"], levels["selected"] = levels["selected"], levels["raw"]

        self.mutate(swap)

    def test_histogram_types_and_empty_task(self):
        item = dict(distinct=[0, 0], upper_count=0, upper_fraction=None, movable=0)
        self.assertEqual(p.ceiling(item, 0, 2), ([0, 0], 0))
        for bad in ([0.0, 0], [-1, 1], [False, 0], [0]):
            with self.assertRaises(ValueError):
                p.ceiling(dict(item, distinct=bad), 0, 2)
