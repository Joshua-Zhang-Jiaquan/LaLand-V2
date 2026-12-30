"""Ensure the draft cannot silently promote a routing diagnostic into an answer claim."""

import copy
import unittest

import joint_records as j


class TestJoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = j.load()

    def fresh(self):
        return copy.deepcopy(self.source)

    def test_render(self):
        j.verify()

    def test_wrong_direct_decision_or_work(self):
        for field, value in (("max_first_nll_error", 1e-6), ("bank_preparations", 1504),
                             ("pointer_extra_lookups", 0), ("mismatched_queries", 2)):
            d = self.fresh()
            d["joint-direct.json"]["execution"]["overall"][field] = value
            with self.assertRaises(ValueError):
                j.render(d)

    def test_unequal_direct_correctness(self):
        d = self.fresh()
        d["joint-direct.json"]["execution"]["linked"]["first"] -= 1
        with self.assertRaises(ValueError):
            j.render(d)

    def test_reject_unsupported_transfer(self):
        d = self.fresh()
        d["phrase-natural.json"]["results"]["decision"]["replay_justified"] = True
        with self.assertRaises(ValueError):
            j.phrase(d)

    def test_broken_natural_pair(self):
        d = self.fresh()
        d["phrase-natural.json"]["results"]["primary"]["losses"] += 1
        with self.assertRaises(ValueError):
            j.phrase(d)

    def test_wrong_panel(self):
        d = self.fresh()
        d["joint-generation.json"]["source"]["eligible_for_nomination"] = True
        with self.assertRaises(ValueError):
            j.render(d)

    def test_lost_question(self):
        d = self.fresh()
        d["joint-generation.json"]["results"]["linked"]["tasks"]["related"]["counts"][
            "joint_exact"
        ] -= 1
        with self.assertRaises(ValueError):
            j.render(d)

    def test_wrong_sign(self):
        d = self.fresh()
        d["joint-generation.json"]["results"]["linked"]["overall"]["metrics"]["causal_nll"][
            "contrasts"
        ]["joint_minus_lookup"]["estimate"] *= -1
        with self.assertRaises(ValueError):
            j.render(d)

    def test_text_cost(self):
        d = self.fresh()
        d["joint-text.json"]["results"]["4096"]["full"]["cells"]["joint"]["estimate"] += 0.1
        with self.assertRaises(ValueError):
            j.render(d)

    def test_change_to_gate(self):
        d = self.fresh()
        d["phrase.json"]["results"]["counts"]["direct"]["crowded"]["P1R1"]["accepted"] = 1
        with self.assertRaises(ValueError):
            j.phrase(d)

    def test_no_bridge_gain(self):
        d = self.fresh()
        d["phrase.json"]["results"]["counts"]["indirect"]["crowded"]["P1R0"]["protected"] = 1
        with self.assertRaises(ValueError):
            j.phrase(d)
