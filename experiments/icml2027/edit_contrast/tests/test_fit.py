"""Analytical gradient, invariance, protocol and one-step integration checks."""

from math import log
from unittest import TestCase
from unittest.mock import patch

import torch

from equality_probe import run as base
from edit_contrast import run
from page_comparison.reader import build
from edit_contrast.loss import VARIANTS, contrast


class Tests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.z = torch.randn(4, 9, dtype=torch.float64, requires_grad=True)
        self.y = torch.tensor([6, 3, 3, 6])

    def test_centered_gradient_and_temperature(self):
        # Reference uses an explicit pair of candidate logits and a 4x4 projector.
        s = self.z.new_tensor([1, -1, -1, 1])
        q = torch.eye(4, dtype=self.z.dtype) - 0.25
        u = q @ (self.z[:, 6] - self.z[:, 3]).detach()
        for variant in VARIANTS:
            raw, meta = contrast(self.z, self.y, variant)
            temp = max(0.001, u.norm().item() / 2) if variant == "scaled" else 1.
            self.assertAlmostEqual(meta["temperature"], temp)
            self.assertAlmostEqual(raw.detach().item(), torch.log1p((-s*u/temp).exp()).mean().item())
            g = q @ (-s * torch.sigmoid(-s*u/temp)) / (4*temp)
            ref = torch.zeros_like(self.z)
            ref[:, 3], ref[:, 6] = -g, g
            torch.testing.assert_close(torch.autograd.grad(raw, self.z)[0], ref)

    def test_common_logit_bias_swap_and_row_permutation(self):
        p = torch.tensor([0, 3, 1, 2])
        for variant in VARIANTS:
            a = contrast(self.z, self.y, variant)[0]
            z = self.z + torch.randn(1, 9) + torch.randn(4, 1)
            z = z.clone()
            z[:, [3, 6]] = z[:, [6, 3]]
            b = contrast(z[p], (9 - self.y)[p], variant)[0]
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(torch.autograd.grad(a, self.z)[0], torch.autograd.grad(b, self.z)[0])

    def test_flat_and_invalid(self):
        flat = torch.zeros_like(self.z, requires_grad=True)
        a, stats = contrast(flat, self.y, "scaled")
        self.assertAlmostEqual(a.detach().item(), log(2))
        self.assertEqual(stats["temperature"], 0.001)
        self.assertEqual(stats["spread"], 0.)
        torch.testing.assert_close(torch.autograd.grad(a, flat)[0][:, 6],
                                   flat.new_tensor([-125, 125, 125, -125]))
        for labels in (self.y[:2], self.y * 0, self.y + 3, -self.y, torch.arange(4),
                       self.y.float(), torch.tensor([0, 0, 1, 0])):
            with self.assertRaises(ValueError):
                contrast(self.z, labels, "scaled")
        for scores in (self.z * float("nan"), self.z.T):
            with self.assertRaises(ValueError):
                contrast(scores, self.y, "scaled")
        with self.assertRaises(ValueError):
            contrast(self.z, self.y, "alternate")

    def test_one_update_matches_and_keeps_module_intact(self):
        for variant in VARIANTS:
            for reader in ("plain", "product"):
                with self.subTest(variant=variant, reader=reader):
                    self._compare_update(variant, reader)

    def _compare_update(self, variant, reader):
        def init():
            return base.model_for("P2") if reader == "plain" else build("P2", reader)

        f = base.F
        m = init()
        # The local patch shortens the optimizer loop only in this test.
        with patch.object(base, "UPDATES", 1), patch.object(run, "UPDATES", 1):
            t = run.fit(m, print, variant=variant)
        self.assertIs(base.F, f)
        self.assertAlmostEqual(t["total"][0],
                               t["losses"][0] + 0.1*t["contrast"][0]["auxiliary"], places=5)
        z = init()
        ref = base.predict(z, base.quartet(True, 0, 640), "intact")[0]
        opt = torch.optim.AdamW(z.parameters(), lr=0.003, betas=(0.9, 0.95),
                                weight_decay=0.01, eps=1e-8, fused=False, foreach=False)
        y = torch.tensor([91, 90, 90, 91])
        target = f.cross_entropy(ref, y) + .1 * contrast(ref, y, variant)[0]
        target.backward()
        torch.nn.utils.clip_grad_norm_(z.parameters(), 1.)
        opt.step()
        self.assertEqual(base.signature(m), base.signature(z))
