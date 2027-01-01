"""Optional tiny Torch check. No checkpoint, real text or measured report."""
import unittest
from unittest.mock import patch


class Generated(unittest.TestCase):
    def test_views_and_causal_append(self):
        import torch
        from cycle_four import model
        from first_latency.run import controls, request
        from first_latency import ACCEPT, CASES, fixture
        from first_read.score import as_single

        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            live = model.make("F2", "tiny").eval()
            single = as_single(live)
        models = dict(L=live, S=single)
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            for case in CASES:
                x, y = fixture(case, live.cfg.text_vocab)
                prefix = torch.tensor([x], dtype=torch.long)
                warm = controls(models, prefix, y, case)
                for key, net in models.items():
                    self.assertFalse(net.refiner._forward_hooks or net.refiner.query._forward_hooks)
                    seen = []
                    original = net.denoise

                    def watch(tokens, *args):
                        seen.append(tokens.flatten().tolist())
                        return original(tokens, *args)

                    with patch.object(net, "denoise", side_effect=watch):
                        sig, _ = request(net, prefix, y, case)
                    self.assertEqual(sig, warm[key]["signature"])
                    self.assertEqual(seen, [y[:i] + [net.cfg.mask_id]*(32-i) for i in range(ACCEPT)])
                    self.assertEqual(prefix.tolist(), [x])
