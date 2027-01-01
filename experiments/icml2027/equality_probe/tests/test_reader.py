"""Controls for the short synthetic run. One CPU thread and no data files."""
import unittest
from unittest.mock import patch

import torch

from equality_probe.design import ARMS, LABELS, quartet
from equality_probe.run import max_change, model_for, predict, signature


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    @torch.no_grad()
    def test_identical_parameters_and_prefix_isolation(self):
        pins = set()
        q = quartet(False, 3, 640)
        for arm in ARMS:
            net = model_for(arm).eval()
            pins.add(signature(net))
            with (patch.object(net.copy_head, "prepare", side_effect=AssertionError()),
                  patch.object(net.refiner, "condition", wraps=net.refiner.condition) as condition,
                  patch.object(net.refiner.cells[0], "forward",
                               wraps=net.refiner.cells[0].forward) as step):
                z, hits = predict(net, q, "intact")
            self.assertTrue(all(hits))
            self.assertEqual(condition.call_count, 1)
            self.assertEqual(step.call_count, int(arm[1]))
            if len(step.call_args_list) == 2:
                self.assertIs(step.call_args_list[0].args[1], step.call_args_list[1].args[1])
                without, _ = predict(net, q, "no_feedback")
                self.assertGreater(max_change(z, without), 0.0)
            other, _ = predict(net, q, "intact", future=True, order=q.order[::-1])
            self.assertLessEqual(max_change(z, other), 0.00002)
            missing, _ = predict(net, q, "no_memory")
            self.assertLessEqual(max_change(missing, missing[0].expand_as(missing)), 0.00002)
            self.assertEqual(z.shape, (4, 96))
        self.assertEqual(len(pins), 1)

    def test_gradients_reach_the_mechanism(self):
        q = quartet(True, 9, 640)
        for arm in ("P2", "D2"):
            net = model_for(arm).train()
            z, _ = predict(net, q, "intact")
            torch.nn.functional.cross_entropy(z, torch.tensor(LABELS)).backward()
            self.assertTrue(all(p.grad is None for p in net.copy_head.parameters()))
            for component in (net.refiner.query, net.refiner.readout, net.refiner.exact,
                              net.refiner.cells[0], net.refiner.output):
                self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                                    and p.grad.abs().max() > 0 for p in component.parameters()))
        with self.assertRaises(ValueError):
            predict(net, q, "intact", order=(0, 0, 1, 1))
        with self.assertRaises(ValueError):
            max_change(z, z + float("nan"))
