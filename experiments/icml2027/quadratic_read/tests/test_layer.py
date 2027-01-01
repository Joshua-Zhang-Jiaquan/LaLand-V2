"""Generated CPU checks for quadratic features, gradients and native P2 integration."""

from math import sqrt
import unittest

import torch

from equality_probe.run import predict, signature
from quadratic_read.layer import MODES, Quadratic, build, compare, switch
from scattered_values import train


def direct(layer, bank, mode):
    """One complete pair, explicit FP64 Gram matrices, independent of packed reductions."""
    pages = bank[0, 0, :, 16:, :].transpose(0, 1).reshape(2, 16, 16).double()
    x = pages / (pages.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    gram = (x.transpose(1, 2) @ x) / 16 - torch.eye(16, dtype=x.dtype)
    packed = torch.stack([gram[:, i, j] * (1 if i == j else sqrt(2))
                          for i in range(16) for j in range(i, 16)], -1)
    a, b = packed @ layer.reduce.weight.double().T
    terms = a*a + b*b
    if mode == "distance":
        terms = terms - 2*a*b
    vector = torch.cat((terms, terms.sum().view(1) / 16))
    return layer.project.weight.double() @ (vector * (3*136 / (2*15)))


class QuadraticRead(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(104)

    @staticmethod
    def active(mode):
        layer = Quadratic(16, 32, mode)
        torch.nn.init.normal_(layer.project.weight, std=0.03)
        return layer

    def test_reference_and_derivatives(self):
        for mode in MODES[1:]:
            layer = self.active(mode)
            v = torch.randn(1, 1, 2, 48, 8)
            v[..., 17, :] = v[..., 16, :]  # Equal sort keys.
            v.requires_grad_()
            y = layer(v, torch.ones(1, 1, 48, dtype=torch.bool))[0, 0, 0]
            expected = direct(layer, v, mode)
            torch.testing.assert_close(y.double(), expected, atol=2e-6, rtol=2e-5)
            args = (v, layer.reduce.weight, layer.project.weight)
            dy = torch.randn_like(y)
            grad = torch.autograd.grad(y, args, dy)
            ref = torch.autograd.grad(expected, args, dy.double())
            for x, z in zip(grad, ref, strict=True):
                self.assertGreater(x.abs().sum().item(), 0.)
                torch.testing.assert_close(x, z, atol=3e-5, rtol=1e-4)

    def test_only_distance_has_mixed_term(self):
        a, b = torch.randn(2, 16, dtype=torch.double)
        for mode in MODES[1:]:
            def f(x, y):
                return compare(x, y, mode)

            mixed = f(a, a) + f(b, b) - f(a, b) - f(b, a)
            d = -2 * 13.6 * (a-b).square() if mode == "distance" else torch.zeros_like(a)
            torch.testing.assert_close(mixed, torch.cat((d, d.mean().view(1))),
                                       atol=1e-12, rtol=1e-12)

    def test_exact_side_and_slot_exchange(self):
        v = torch.randn(2, 3, 2, 48, 8)
        recent, a, b = v.split(16, dim=-2)
        other = torch.cat((recent, b.roll(3, -2), a.flip(-2)), -2)
        duplicated = torch.cat((recent, a, a.roll(-1, -2)), -2)
        ok = torch.ones(2, 3, 48, dtype=torch.bool)
        for mode in MODES[1:]:
            layer = self.active(mode)
            delta = layer(v, ok)
            self.assertEqual(delta.shape, (2, 3, 1, 32))
            self.assertTrue(torch.equal(delta, layer(other, ok)))
            self.assertTrue(torch.equal(delta, layer(v.flip(0), ok).flip(0)))
            zero = torch.count_nonzero(layer(duplicated, ok)).item() == 0
            self.assertEqual(zero, mode == "distance")

    def test_missing_slots_are_a_no_op_even_with_nonfinite_padding(self):
        for mode in MODES[1:]:
            layer = self.active(mode)
            v = torch.randn(2, 2, 2, 48, 8)
            valid = torch.ones(2, 2, 48, dtype=torch.bool)
            valid[0, 0, 16] = valid[0, 1, 47] = False
            expected = layer(v, valid)
            v[0] = torch.nan
            v[..., :16, :] = torch.nan
            valid[..., :16] = False
            v.requires_grad_()
            y = layer(v, valid)
            self.assertTrue(torch.equal(expected, y))
            self.assertEqual(y[0].count_nonzero().item(), 0)
            self.assertGreater(y[1].count_nonzero().item(), 0)
            y.sum().backward()
            self.assertEqual(v.grad[0].count_nonzero().item(), 0)
            self.assertEqual(v.grad[..., :16, :].count_nonzero().item(), 0)
            for item in (v, *layer.parameters()):
                self.assertTrue(torch.isfinite(item.grad).all())

    def test_p2_start_and_causal_controls(self):
        q = train(2)
        native, base = build("P2", "native")
        with torch.no_grad():
            original, pages = predict(native, q, "intact")
        augmented = []
        for mode in MODES[1:]:
            model, witness = build("P2", mode)
            self.assertEqual(witness, base)
            augmented.append(signature(model))
            self.assertEqual(sum(w.numel() for w in model.pair.parameters()), 2720)
            logits, hits = predict(model, q, "intact")
            self.assertEqual(pages, hits)
            self.assertTrue(torch.equal(logits, original))
            logits[:, 91].sum().backward()
            self.assertGreater(model.pair.project.weight.grad.abs().sum().item(), 0.)
            self.assertEqual(model.pair.reduce.weight.grad.count_nonzero().item(), 0)
            torch.nn.init.normal_(model.pair.project.weight, std=0.01)
            with torch.no_grad():
                before = signature(model)
                z, hits = predict(model, q, "intact")
                self.assertFalse(torch.equal(z, original))
                with switch(model, "off"):
                    self.assertTrue(torch.equal(predict(model, q, "intact")[0], original))
                for kw in (dict(future=True), dict(order=q.order[::-1])):
                    alt, ids = predict(model, q, "intact", **kw)
                    self.assertEqual(ids, hits)
                    torch.testing.assert_close(alt, z, atol=2e-5, rtol=0.)
                for control in ("no_sparse", "no_memory"):
                    off = predict(native, q, control)[0]
                    self.assertTrue(torch.equal(predict(model, q, control)[0], off))
                self.assertEqual(signature(model), before)
                self.assertEqual(model.pair.mode, mode)
        self.assertEqual(*augmented)

    def test_intervention_and_rejection(self):
        net, _ = build("P2", "distance")
        control, _ = build("P2", "additive")
        torch.nn.init.normal_(net.pair.project.weight, std=0.01)
        control.load_state_dict(net.state_dict(), strict=True)
        with self.assertRaisesRegex(RuntimeError, "interrupted"), switch(net, "additive"):
            v = torch.randn(3, 1, 2, 48, 8)
            valid = torch.ones(3, 1, 48, dtype=torch.bool)
            self.assertTrue(torch.equal(control.pair(v, valid), net.pair(v, valid)))
            raise RuntimeError("interrupted")
        self.assertEqual(net.pair.mode, "distance")
        for a, b in ((v.double(), valid), (v, valid.long()), (v, valid[..., :-1]),
                     (v[..., :-1, :], valid), (v.transpose(1, 2), valid)):
            with self.assertRaises(ValueError):
                net.pair(a, b)
        for arm, mode in (("P1", "distance"), ("P2", "unsupported")):
            with self.assertRaises(ValueError):
                build(arm, mode)
