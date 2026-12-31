import unittest
import numpy as np
from context_value import COUNT, DOMAINS, describe, effects


class TestPaired(unittest.TestCase):
    def setUp(self):
        self.x = np.full((4, 4 * COUNT, 2), 6.25)

    def test_short_difference_is_not_a_context_gain(self):
        self.x[1] -= 0.25
        r = describe(self.x)
        self.assertEqual(r["F2_vs_F1_16k"]["mean"], 0.25)
        self.assertEqual(r["F2_vs_F1_extra_context"]["interval"], [0.0, 0.0])
        self.assertEqual(r["F2_vs_F1_extra_context"]["positive"], 0)

    def test_coupling_and_sign(self):
        # Shared document effects must cancel exactly within the bootstrapped contrast.
        shared = np.arange(4 * COUNT) / 128
        self.x[:, :, 1] -= shared
        self.x[1, :, 1] -= 0.125
        self.x[3, :COUNT, 1] += 0.125
        r = describe(self.x)
        self.assertEqual(r["F2_vs_F1_extra_context"]["interval"], [0.125, 0.125])
        self.assertEqual(r["H2_vs_H1_extra_context"]["mean"], -0.125 / 4)
        self.assertEqual(r["H2_vs_H1_extra_context"]["domains"][DOMAINS[0]], -0.125)
        self.assertEqual(r["H2_vs_H1_extra_context"]["negative"], COUNT)
        self.assertEqual(r, describe(self.x))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            effects(self.x[:3])
        for value in (np.inf, np.nan, -1.0, 0.0):
            self.x[0, 0, 1] = value
            with self.assertRaises(ValueError):
                effects(self.x)


def test_pinned_steps_include_retrieval():
    from context_value.__main__ import retrieval_due

    meta = dict(cost_steps={"24.0": 7040})
    assert all(retrieval_due(i, meta) for i in (128, 2048, 4096, 6144, 7040, 8834))
    assert not retrieval_due(1024, meta)
    assert not retrieval_due(7040, dict(cost_steps={}))
