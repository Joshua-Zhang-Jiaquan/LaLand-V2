"""Counterfactual checks that use no private information."""

import unittest

from shared_results.public import changes, load, verify


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.pack = load()
        self.p, self.g, self.train, self.t = self.pack

    def test_results(self):
        self.assertEqual(verify(*self.pack), ([235, 244, 210, 363], [4, 40, 4, 40]))
        self.assertEqual(changes([self.t["correctness"]["update"]], 0, 3), (8, 1))

    def test_no_new_lookup(self):
        self.p["work"]["protected"]["linked"]["pointer_extra_lookups"] = 1
        with self.assertRaises(ValueError):
            verify(*self.pack)

    def test_approval(self):
        self.g["eligible_for_nomination"] = True
        with self.assertRaises(ValueError):
            verify(*self.pack)

    def test_mismatched_gate(self):
        self.train["gate"] = "0" * 64
        with self.assertRaises(ValueError):
            verify(*self.pack)

    def test_net_sign(self):
        self.p["results"]["single"]["net"]["metrics"]["net_exact"]["cells"]["protected_copy"][
            "estimate"
        ] = -1.0
        with self.assertRaises(ValueError):
            verify(*self.pack)

    def test_wrong_interaction(self):
        self.p["results"]["linked"]["overall"]["metrics"]["exact"]["contrasts"]["interaction"][
            "estimate"
        ] *= -1
        with self.assertRaises(ValueError):
            verify(*self.pack)

    def test_numerical_tolerance(self):
        self.p["results"]["diagnostics"]["native"]["maxima"]["global_excess"] = 0.001001
        with self.assertRaises(ValueError):
            verify(*self.pack)

    def test_identical_margins_with_swapped_answers(self):
        d = self.t["correctness"]["related"]
        d.update({"00001": 1, "00010": 1, "00000": 8, "00011": 118})
        with self.assertRaisesRegex(ValueError, "disagreement"):
            verify(*self.pack)

    def test_reference(self):
        self.p["baseline"]["queries"] = 512
        with self.assertRaises(ValueError):
            verify(*self.pack)

    def test_outcomes(self):
        self.g["results"]["conditions"]["removed"]["accepted"] = 1
        with self.assertRaises(ValueError):
            verify(*self.pack)
