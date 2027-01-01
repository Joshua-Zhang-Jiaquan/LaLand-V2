from unittest import TestCase
from unittest.mock import patch

import torch

from equality_probe.design import LABELS, quartet
from equality_probe.run import model_for, predict, signature
from page_comparison.reader import OPTIONS, build, compare
from page_comparison.run import additional


def normalize(x):
    return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


class PairTests(TestCase):
    def test_direct_reference_and_symmetry(self):
        torch.manual_seed(42)
        bias = torch.randn(2, 3, 32, 32, requires_grad=True)
        v = torch.randn(2, 3, 2, 48, 8, requires_grad=True)
        keep = torch.ones(2, 3, 48, dtype=torch.bool)
        bv = torch.cat((v[..., :16, :], v[..., 32:, :], v[..., 16:32, :]), -2)
        for k in OPTIONS:
            y, present = compare(bias, v, keep, k)
            self.assertTrue(present.all())
            self.assertEqual(tuple(y.shape), (2, 3, 32, 16))
            direct = []
            for j in (0, 16):
                p = torch.softmax(bias[..., j:j+16], -1)
                slots = torch.cat(tuple(v[..., 16+j:32+j, :].unbind(2)), -1)
                direct.append(normalize(torch.einsum("bsti,bsid->bstd", p, slots)))
            a, b = direct
            expected = {"sum": (a+b)/2, "squares": (a*a+b*b)/2, "product": a*b}[k]
            torch.testing.assert_close(y, expected, atol=2e-6, rtol=5e-6)
            swapped, _ = compare(bias.roll(16, -1), bv, keep, k)
            self.assertTrue(torch.equal(swapped, y))
            weight = torch.randn_like(y)
            for x, z in zip(torch.autograd.grad(y, (bias, v), weight),
                            torch.autograd.grad(expected, (bias, v), weight), strict=True):
                torch.testing.assert_close(x, z, atol=2e-5, rtol=3e-5)

    def test_no_ghost_read(self):
        torch.manual_seed(42)
        bias = torch.randn(2, 1, 32, 32, requires_grad=True)
        v = torch.randn(2, 1, 2, 48, 8, requires_grad=True)
        mask = torch.ones(2, 1, 48, dtype=torch.bool)
        mask[0, :, 16:32] = False
        mask[1, :, 32:] = False
        for k in OPTIONS:
            r, valid = compare(bias, v, mask, k)
            self.assertFalse(valid.any())
            self.assertEqual(int(r.count_nonzero()), 0)
            for x in torch.autograd.grad(r.sum(), (bias, v)):
                self.assertEqual(int(x.count_nonzero()), 0)
        with self.assertRaises(ValueError):
            compare(bias, v, mask, "unknown")
        with self.assertRaises(ValueError):
            build("D1", "sum")

    @torch.no_grad()
    def test_prefix_and_identity(self):
        q = quartet(False, 8, 640)
        for arm in ("P1", "P2"):
            native = model_for(arm).eval()
            ref, hits = predict(native, q, "intact")
            for k in OPTIONS:
                net = build(arm, k).eval()
                self.assertEqual(signature(net), signature(native))
                with patch.object(net.refiner, "condition", wraps=net.refiner.condition) as calls:
                    live, got = predict(net, q, "intact")
                self.assertEqual(calls.call_count, 1)
                self.assertEqual(got, hits)
                self.assertFalse(torch.equal(live, ref))
                z, _ = predict(net, q, "intact", future=True)
                self.assertTrue(torch.equal(live, z))
                no, _ = predict(net, q, "no_sparse")
                no_control, _ = predict(native, q, "no_sparse")
                self.assertTrue(torch.equal(no, no_control))
                net.refiner.enabled = False
                off, _ = predict(net, q, "intact")
                self.assertTrue(torch.equal(off, ref))

    def test_loss_differentiates(self):
        net = build("P2", "product")
        z, _ = predict(net, quartet(True, 42, 640), "intact")
        torch.nn.functional.cross_entropy(z, torch.tensor(LABELS)).backward()
        for layer in (net.refiner.exact, net.refiner.gates, net.refiner.cells[0]):
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                                and p.grad.abs().max() > 0 for p in layer.parameters()))
        with (patch("page_comparison.run.LAYOUTS", 1), patch("page_comparison.run.FAMILIES", 1)):
            rows = additional(net, "P2")
        self.assertEqual(len(rows), 2 + 4 + 4)
        self.assertTrue(net.refiner.enabled)
