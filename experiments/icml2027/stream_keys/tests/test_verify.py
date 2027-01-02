"""Cross two independent implementations with repeats, ties and censored columns."""

from dataclasses import replace
import unittest

import numpy as np

from sketch_clock import rows
from stream_keys import batch, verify
from stream_keys.online import N, PROMPT, Reader
from stream_keys.tests.test_online import generated


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        w, s, r, t, heads, _ = generated()
        cls.args = (w, s, r, t, heads)
        cls.panel = batch.build(*cls.args)

    def test_every_row_with_both_implementations(self):
        for fast in (False, True):
            with self.subTest(fast=fast):
                result = verify.replay(*self.args, self.panel, fast=fast)
                self.assertEqual(result["predictions"], N)
                self.assertEqual(result["second_queries"], N-1)
                self.assertEqual(result["index_bytes"], 7295576)
                self.assertLessEqual(result["law_error"], 1.e-12)
                self.assertLessEqual(result["loss_error"], 1.e-12)

    def test_a_wrong_committed_key_cannot_pass(self):
        w, s, r, t, heads = self.args
        resolver = rows.TraceMap(r, w[:PROMPT])
        with Reader(t, heads, fast=True) as reader:
            reader.prefill(w[:PROMPT])
            reader.forecast(s[:1], resolver.row(r, 0))
            step = reader.pending
            with self.assertRaises(ValueError):
                verify.check_step(replace(step, key=~step.key), self.panel, 0)
            with self.assertRaises(ValueError):
                verify.check_step(replace(step, second=step.key), self.panel, 0)

    def test_prompt_states_cannot_enter_replay(self):
        w, s, r, t, heads = self.args
        with self.assertRaises(ValueError):
            verify.replay(w, np.vstack([s[-1:], s]), r, t, heads, self.panel, fast=True)
