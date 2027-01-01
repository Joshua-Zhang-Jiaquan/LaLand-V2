"""CPU mirror of the warmup timer and its non-global dependency injection."""

from types import SimpleNamespace
from unittest import TestCase, mock

import torch
from state_trial import update
from sustained_step.sections import Sections, PHASES


class TestSections(TestCase):
    def test_private_clock(self):
        timer = Sections(torch.device("cpu"))
        fn = timer.bind_step()
        self.assertIsNot(fn, update._step)
        self.assertIs(fn.__code__, update._step.__code__)
        self.assertIs(fn.__globals__["train"].execution, timer)
        self.assertIsNot(update.train.execution, timer)
        self.assertIsNot(fn.__globals__["_Rows"], update._Rows)
        self.assertIs(fn.__globals__["train"].Batch, update.train.Batch)
        with mock.patch.object(timer, "_mark", side_effect=range(0, 60, 3)):
            for name in PHASES:
                with timer.section(None, name):
                    pass
        self.assertEqual(timer.finish(), [3e-9] * 10)
        with self.assertRaises(ValueError):
            with timer.section(None, "optimizer"):
                pass

    def test_device_conversion(self):
        # Fixed synthetic milliseconds, with no CUDA initialization.
        timer = Sections(torch.device("cpu"))
        timer.stream = object()
        first = SimpleNamespace(elapsed_time=lambda end: end)
        timer.samples = [(first, i * 3.) for i in range(10)]
        self.assertEqual(timer.finish(), [i * 3. / 1000. for i in range(10)])

    def test_no_partial_result(self):
        timer = Sections(torch.device("cpu"))
        for trace, name in ((None, "targets"), (object(), "inputs")):
            with self.assertRaises(ValueError):
                with timer.section(trace, name):
                    pass
        with self.assertRaises(RuntimeError):
            with timer.section(None, "inputs"):
                raise RuntimeError("stop")
        with self.assertRaises(ValueError):
            timer.finish()
        with self.assertRaises(ValueError):
            with timer.section(None, "inputs"):
                pass
