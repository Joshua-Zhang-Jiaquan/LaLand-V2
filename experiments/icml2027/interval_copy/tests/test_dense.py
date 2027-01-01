import unittest

from confirmation_training.binding import bind
from guard_greedy.tests.test_tiny import tiny
from interval_copy.dense import compare


class Tiny(unittest.TestCase):
    def test_equivalent_dense_decisions(self):
        for r in bind(tiny, compare=compare)():
            with self.subTest(queries=r["queries"], bf16=r["bf16"]):
                self.assertEqual((r["emissions"], r["lookups"]), (12, 12))
                self.assertEqual(r["greedy_mismatches"], 0)
                self.assertTrue(r["admitted"] and r["replay_equal"] and r["native_base_id_match"])
                self.assertLess(r["max_dense_nats"], 1e-10)
                self.assertLess(r["max_normalization_error"], 1e-11)
