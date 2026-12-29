"""Generated examples only. No model, artifact, scheduler or training data access."""

import math
from types import SimpleNamespace
import unittest

from copy_support.diagnostic import (
    Capture,
    linked_items,
    linked_match,
    packet,
    commitments,
    ORDERING,
    ROOT,
)
from copy_support.support import (
    Block,
    Panel,
    check_prefix,
    conflicts,
    partition,
    slot,
    summarize,
    targets,
    winner,
)


def example(proposal, target, values):
    return slot(proposal, target, [7, 8, 7] + [-1] * 29, values + [0.0] * 29)


def slots():
    return (
        example(7, 9, [0.4, 0.1, 0.25]),
        example(7, 7, [0.4, 0.0, 0.25]),
        example(7, 8, [0.4, 0.1, 0.25]),
        example(7, 7, [0.4, 0.1, 0.25]),
    )


class List(list):
    def tolist(self):
        return list(self)


class Support(unittest.TestCase):
    def test_exact_harm_and_ceiling(self):
        miss, pure, wrong, correct = slots()
        self.assertTrue(miss.unsupported and pure.all_mass_correct and correct.correct)
        self.assertFalse(wrong.unsupported or wrong.correct or correct.all_mass_correct)
        for s, bad in zip(slots(), (0.75, 0.0, 0.65, 0.1), strict=True):
            self.assertAlmostEqual(s.ceiling, -math.log1p(-0.5 * bad), places=15)
        for p in (0.001, 0.25, 1.0):
            delta = lambda a, m: math.log(p) - math.log(p * (1 - 0.5 * m) + 0.5 * a)
            self.assertAlmostEqual(delta(0, 0.75), miss.ceiling)
            self.assertLessEqual(delta(0.65, 0.65), 0)
            self.assertLessEqual(delta(0.1, 0.75), wrong.ceiling + 1e-15)
            if p < 0.01:
                self.assertLess(delta(0.1, 0.75), 0)
            else:
                self.assertGreater(delta(0.1, 0.75), 0)

    def test_nonmatching_mass_survives_rounding(self):
        s = example(7, 7, [0.75, 1e-25, 0.0])
        self.assertFalse(s.all_mass_correct)
        self.assertEqual(s.ceiling, 0.5e-25)
        self.assertFalse(example(7, 8, [0.75, 1e-25, 0.0]).unsupported)

    def test_malformed_lanes(self):
        for v in (-0.1, math.nan, math.inf, 0.8):
            with self.assertRaises(ValueError):
                example(7, 9, [0.5, v, 0.25])
        for p, y in ((-1, 7), (7, -2), (9, 7), (7, 248070)):
            with self.assertRaises(ValueError):
                example(p, y, [0.6, 0.0, 0.0])
        with self.assertRaises(ValueError):
            slot(7, 7, [7] + [-1] * 31, [0.7, 0.1] + [0.0] * 30)

    def test_four_correct_and_support_are_distinct(self):
        miss, pure, wrong, _ = slots()
        blocks = [
            Block(0, 0, (miss,) * 4),
            Block(1, 4, (pure,) * 4),
            Block(2, 8, (wrong,) * 4),
            Block(3, 9, slots()),
        ]
        d = summarize(blocks)
        self.assertEqual(d["support"], dict(zero=1, partial=1, full=2))
        self.assertEqual((d["four_correct"], d["total"]["top_correct"]), (1, 6))
        self.assertEqual(d["total"]["slots"], 16)
        self.assertEqual(d["total"]["unsupported_harm"], 5)
        self.assertEqual(d["total"]["all_mass_correct"], 5)
        self.assertEqual(d["total"]["mixed_mass"], 6)
        self.assertEqual([s["unsupported_harm"] for s in d["by_slot"]], [2, 1, 1, 1])
        self.assertAlmostEqual(d["total"]["unsupported_penalty_nats"], 5 * miss.ceiling)
        self.assertAlmostEqual(
            d["total"]["ceiling_per_selected_slot"],
            sum(s["ceiling_nats"] for s in d["by_slot"]) / 16,
        )
        with self.assertRaises(ValueError):
            summarize([blocks[0], blocks[0]])

    def test_ties_length_then_block_no_incomplete_winner(self):
        v = [None] * 16
        self.assertEqual(winner(v), (None, ()))
        v[6] = v[8] = v[7] = -10
        self.assertEqual(winner(v), (6, (6, 7, 8)))
        v[14] = -9
        self.assertEqual(winner(v), (14, (14,)))
        with self.assertRaises(ValueError):
            winner(v[:-1])
        with self.assertRaises(ValueError):
            winner([False] * 16)

    def test_activation_covers_every_block_even_with_ties(self):
        cal = Panel(10, "calibration")
        values = [None] * 16
        values[0], values[1], values[8], values[15] = 11, 12, 12, 10
        calls = []

        def observe(i):
            calls.append(i)
            return slots()

        cal.record(0, values, observe)
        cal.record(1, [10] * 16, observe)
        cal.record(2, [None] * 16, observe)
        self.assertEqual(calls, [0, 1, 8, 0])
        self.assertEqual(cal.best, {0: 12, 1: 10})
        self.assertEqual(cal.maxima[0].index, 1)
        self.assertEqual(cal.selected({0, 1})["ties_across_lengths"], 2)
        actual = cal.actual()
        self.assertEqual(actual["active_document_maxima"]["blocks"], 1)
        self.assertEqual(actual["all_activated"]["total"]["slots"], 12)
        self.assertEqual(actual["all_activated"]["blocks_by_length"], {"4096": 2, "16384": 1})
        self.assertEqual(actual["activated_by_length"]["4096"]["documents"], 1)
        with self.assertRaises(ValueError):
            cal.record(2, values, observe)

    def test_out_ignores_inactive_targets(self):
        panel = Panel(5, "natural")
        panel.record(0, [5] * 16, lambda _: self.fail("inactive target read"))
        panel.record(1, [6] + [None] * 15, lambda _: slots())
        self.assertEqual(list(panel.maxima), [1])
        self.assertEqual(panel.actual()["all_activated"]["blocks"], 1)
        self.assertIsNone(
            panel.actual()["activated_by_length"]["16384"]["total"]["ceiling_per_selected_slot"]
        )

    def test_two_distinct_conflict_sets_fail_even_at_same_size(self):
        best = {i: (10 if i < 56 else -1) for i in range(60)}
        expected = dict(documents_strictly_higher=56, documents_tied=0)
        first = conflicts(best, 8, expected)
        other = conflicts(best, 5, expected)
        self.assertEqual(partition(set(best), first, other), (set(range(56)), set(range(56, 60))))
        with self.assertRaises(ValueError):
            partition(set(best), first, set(range(1, 57)))
        with self.assertRaises(ValueError):
            conflicts(best, -1, expected)

    def test_mapping_uses_the_same_clean_suffix_at_both_lengths(self):
        doc = list(range(16384))
        for index in range(16):
            cut = 16128 + (index % 8) * 32
            start = 12288 if index < 8 else 0
            feed = doc[cut - 16 : cut], [doc[start : start + 16], [-1] * 16], [0, -1]
            check_prefix(doc, index, feed)
            self.assertEqual(targets(doc, index), doc[cut : cut + 4])
            for wrong in (index ^ 8, index ^ 1):
                with self.assertRaises(ValueError):
                    check_prefix(doc, wrong, feed)
            with self.assertRaises(ValueError):
                check_prefix(list(reversed(doc)), index, feed)
            recent = (cut - start) // 16 - 1
            with self.assertRaises(ValueError):
                check_prefix(doc, index, (feed[0], [feed[0], [-1] * 16], [recent, -1]))

    def test_training_roles_and_linked_padding(self):
        fit = SimpleNamespace(CAL=("part-02561",), FIT=("screen",), OUT=("part-04609",))
        self.assertEqual(packet(fit, "fit"), fit.FIT)
        self.assertEqual(packet(fit, "calibration"), fit.CAL)
        self.assertEqual(packet(fit, "natural"), packet(fit, "separate"))
        with self.assertRaises(ValueError):
            packet(fit, "development")
        fit.OUT = fit.CAL
        with self.assertRaises(ValueError):
            packet(fit, "natural")
        feeds = [{"protected": 1, "lexical": 2, "supplied": 3}]
        self.assertEqual(linked_items([feeds]), [1])
        self.assertTrue(linked_match([6, 5, 3, 2], [6, 5, -2, -2]))
        self.assertFalse(linked_match([6, 5, 3, 2], [6, 5, 3, 4]))
        for truth in ([-2] * 4, [6, -2, 3, -2], [6, 5, 3, -1]):
            with self.assertRaises(ValueError):
                linked_match([6, 5, 3, 2], truth)

    def test_capture_checks_mask_and_rejects_repeat(self):
        feed = [([1] * 16, [[2] * 16, [3] * 16], [0, 1])]
        mass = SimpleNamespace(ids=List([[2] * 16 + [-1] * 16]))
        reader = SimpleNamespace(address=lambda _: (mass, None, List([False])))
        capture = Capture(reader)
        capture.address(feed)
        with self.assertRaises(ValueError):
            capture.address(feed)
        mass.ids[0][16] = 3
        with self.assertRaises(ValueError):
            Capture(reader).address(feed)

    def test_authenticated_ordering_and_role_drift(self):
        def module(name):
            return SimpleNamespace(
                __file__=ROOT.parent / "copy_calibration" / (name + ".py"), __name__=name
            )

        source = module("ordering")
        source.fit = module("fit")
        source.recheck = module("recheck")
        source.review = module("review")
        source.sha = lambda path: path.name
        source.fit.digest = repr
        source.fit.identity = lambda: {"source": "generated"}
        source.fit.LENGTHS = (4096, 16384)
        source.mix = SimpleNamespace(BETA=0.5, ACTIVE=4)
        review = repr(["recheck.py", "review.py"])
        version = repr(["ordering.py", "ORDERING.md", review])
        records = {
            ORDERING: dict(
                split="training",
                version=version,
                post_hoc=True,
                positive_third=True,
                training="train-pin",
                reference="ref-pin",
            ),
            "train-pin": dict(split="training", provenance=source.fit.identity()),
            "ref-pin": dict(
                split="training",
                matched_counts=True,
                matched_threshold=True,
                training="train-pin",
                review=review,
            ),
        }
        source.review.pinned = lambda path, pin: records[pin]
        self.assertEqual(commitments(source)[2], records[ORDERING])
        for row, key, value in (
            ("train-pin", "split", "development"),
            ("ref-pin", "review", "changed"),
            (ORDERING, "version", "changed"),
        ):
            prev = records[row][key]
            records[row][key] = value
            with self.assertRaises(ValueError):
                commitments(source)
            records[row][key] = prev
