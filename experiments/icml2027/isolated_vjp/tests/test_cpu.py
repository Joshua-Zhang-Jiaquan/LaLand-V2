"""Optional real tiny CPU VJPs. Do not run in an active training process."""
import json
import unittest

import isolated_vjp as probe


class Cpu(unittest.TestCase):
    def test_repeatability_and_restoration(self):
        import torch

        def settings():
            return (torch.are_deterministic_algorithms_enabled(),
                    torch.is_deterministic_algorithms_warn_only_enabled(),
                    torch.backends.cuda.flash_sdp_enabled(),
                    torch.backends.cuda.mem_efficient_sdp_enabled(),
                    torch.backends.cuda.math_sdp_enabled(),
                    torch.backends.cuda.cudnn_sdp_enabled(),
                    torch.is_grad_enabled())

        start = settings()
        rng = torch.get_rng_state()
        report = probe.run_cpu()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(settings(), start)
        self.assertTrue(report["complete"])
        self.assertEqual(report["device"], "cpu")
        self.assertEqual(report["repeats"], 3)
        self.assertEqual(set(report["cases"]), {"attention_initial", "attention_carry",
                                                "pages_unique", "pages_repeated"})
        for name, modes in report["cases"].items():
            self.assertEqual(len(modes), 4 if name.startswith("attention") else 2)
            for entry in modes.values():
                for key in ("forward", "backward"):
                    self.assertEqual(entry[key], dict(hash_equal=True, max_abs=0., max_fraction=0.))
        json.dumps(report, allow_nan=False)

    def test_causality_and_page_multiplicity(self):
        import torch

        for name, fn, xs, vec in probe._cases(torch, torch.device("cpu"), True):
            leaves = [x.detach().requires_grad_() for x in xs]
            y = fn(*leaves)
            self.assertEqual(y.shape, vec.shape)
            if name.startswith("attention"):
                upstream = torch.zeros_like(y)
                upstream[:, :, 0] = 1.
                _, dk, dv = torch.autograd.grad(y, leaves, upstream)
                end = 1 + dk.shape[2] - y.shape[2]
                for g in (dk, dv):
                    self.assertEqual(g[:, :, end:].count_nonzero().item(), 0)
                self.assertGreater(dv[:, :, :end].float().sum().item(), 0.)
            else:
                grad, = torch.autograd.grad(y, leaves, torch.ones_like(y))
                requests = probe._addresses(8, name == "pages_repeated")
                counts = torch.bincount(torch.tensor(requests).flatten(), minlength=32)
                expected = counts.view(1, 32, 1, 1, 1).expand_as(grad).to(grad.dtype)
                self.assertTrue(torch.equal(grad, expected))

    def test_run_requires_explicit_cuda_device(self):
        import torch

        with self.assertRaises(ValueError):
            probe.run(torch.device("cpu"))
