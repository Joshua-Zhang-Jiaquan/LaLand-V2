"""Optional generated-reader parity under historical_reader.launch, without private inputs."""

import os
import unittest
from unittest.mock import patch


class Numerical(unittest.TestCase):
    def test_single_and_frozen_conversion(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        from ordinary_terms.source import historical

        historical()
        import torch
        from cycle_four import model
        from endpoint_correction import score as correction
        from first_read import score
        from shared_stages.capture import measure
        from single_terms import capture

        for arm in ("F1", "F2"):
            with self.subTest(arm=arm), torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(42)
                original = model.make(arm, "tiny").eval()
                seq = torch.randint(0, 24, (1, 4096))
                seq[:, -272:] = seq[:, 64:336]
                ids = seq[0].tolist()
                if arm == "F1":
                    net = original
                    expected = score.measure(original, seq, audit=True)["one"]
                else:
                    net = score.as_single(original)
                    expected = correction.measure(original, seq)["neither"]
                with torch.inference_mode():
                    control = measure(net, "generated", ids)
                self.assertEqual(control["means"]["native"], expected)
                with patch.object(net, "logits", wraps=net.logits) as projection:
                    row = capture._measure(net, ids)
                    self.assertEqual(projection.call_count, 4)
                self.assertEqual(row, dict(mean=expected, native=control["native"]))
                self.assertEqual(capture._mean(row["native"]), expected)
                self.assertFalse(net.refiner.query._forward_hooks)
                self.assertEqual(ids, seq[0].tolist())
                with patch.object(net, "logits", side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        capture._measure(net, ids)
                self.assertFalse(net.refiner.query._forward_hooks)
