"""Synthetic guard checks. No checkpoint, training data or hardware probe."""

from contextlib import contextmanager
from unittest import TestCase

import torch
from torch import nn

import row_projection as rw
from stream_cast.replay import exact


def create():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return rw.state_device.Candidate(
            arm="D2",
            size="tiny",
            width=256,
            device=torch.device("cpu"),
            mode="cpu_mirror",
        ).make()


class Interrupted(RuntimeError):
    pass


@contextmanager
def partial(net):
    # Enter just the first projection without pretending an incomplete row is accepted.
    with rw.state_device.row_scope(net), rw.reuse(net):
        net._lease.entered = True
        layer = net.body[0].qkv
        x = torch.ones(2, layer.in_features)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            value = layer(x)
        yield layer, x, value
        raise Interrupted()


class Projection(TestCase):
    def test_derivatives_do_not_accumulate_in_bf16(self):
        net = create()
        with self.assertRaises(Interrupted), partial(net) as (layer, _, _):
            slot = layer.forward
            p, v = layer.weight, slot.value
            self.assertEqual(slot.calls, 1)
            self.assertFalse(v.requires_grad)
            a, b = [rw._Value.apply(p, v, slot) for _ in range(2)]
            self.assertEqual(a.data_ptr(), b.data_ptr())
            small = torch.full_like(a, 2.0**-8)
            big = torch.ones_like(b)
            (got,) = torch.autograd.grad((a, b), p, (big, small))
            exact(got, big.float() + small.float(), "FP32 accumulation")
            self.assertFalse(torch.equal(got, (big + small).float()))
            self.assertEqual(slot.gradients, 2)
        self.assertFalse(slot.active)
        self.assertIsNone(slot.value)
        self.assertIsNone(net._lease)
        self.assertNotIn("forward", vars(layer))

    def test_signed_zero_transpose_and_fresh_fp32(self):
        net = create()
        with self.assertRaises(Interrupted), partial(net) as (layer, _, _):
            slot = layer.forward
            grad = torch.arange(layer.weight.numel(), dtype=torch.float32)
            grad = grad.reshape(layer.in_features, layer.out_features).T.bfloat16()
            grad[0, 0] = -0.0
            saved = []
            for _ in range(2):
                edge = rw._Value.apply(layer.weight, slot.value, slot)
                (got,) = torch.autograd.grad(edge, layer.weight, grad)
                exact(got, grad.float(), "cast derivative")
                saved.append(got)
            self.assertNotEqual(saved[0].data_ptr(), saved[1].data_ptr())

    def test_nested_and_unfinished_forward(self):
        net = create()
        with self.assertRaises(ValueError), rw.reuse(net):
            self.fail("scope outside row")
        with self.assertRaises(ValueError), rw.row_scope(net):
            with rw.reuse(net):
                self.fail("nested scope")
        with self.assertRaisesRegex(ValueError, "incomplete"), rw.row_scope(net):
            pass
        self.assertFalse(net._in_row)
        self.assertIsNone(net._lease)
        self.assertIs(net.body[0].qkv.forward.__func__, nn.Linear.forward)

    def test_escaped_callback_and_graph(self):
        net = create()
        with self.assertRaises(Interrupted), partial(net) as (layer, x, y):
            f = layer.forward
        with self.assertRaisesRegex(ValueError, "expired"):
            f(x)
        with self.assertRaisesRegex(ValueError, "expired"):
            y.sum().backward()
        self.assertNotIn("forward", vars(layer))
        self.assertIsNone(net._lease)

    def test_reject_low_precision_and_changed_master(self):
        for mode in ("fp32", "payload", "version", "replace", "cache", "mode"):
            net = create()
            with (
                self.subTest(mode=mode),
                self.assertRaises(ValueError),
                partial(net) as (layer, x, y),
            ):
                if mode == "fp32":
                    layer(x)
                elif mode == "cache":
                    with torch.autocast(
                        "cpu", dtype=torch.bfloat16, cache_enabled=True
                    ):
                        layer(x)
                else:
                    if mode == "payload":
                        layer.forward.value.zero_()
                    elif mode == "version":
                        with torch.no_grad():
                            layer.weight.add_(1)
                    elif mode == "mode":
                        layer.eval()
                    else:
                        layer.weight = nn.Parameter(layer.weight.detach().clone())
                    layer.forward.check()
            self.assertIsNone(net._lease)
            self.assertNotIn("forward", vars(layer))

    def test_reject_aliased_and_tied_master(self):
        for tied in (False, True):
            net = create()
            p = net.body[0].out.weight
            net.body[1].out.weight = p if tied else nn.Parameter(p.detach())
            with self.assertRaisesRegex(ValueError, "aliased"), rw.row_scope(net):
                self.fail("shared master")
            self.assertIsNone(net._lease)
            for layer in net.body:
                for k in rw.PROJECTIONS:
                    self.assertNotIn("forward", vars(getattr(layer, k)))

    def test_hook_and_parameter_registration(self):
        net = create()
        handle = net.body[-1].down.register_forward_hook(
            lambda module, args, result: None
        )
        try:
            with self.assertRaisesRegex(ValueError, "untouched"), rw.row_scope(net):
                self.fail("unsupported hook")
        finally:
            handle.remove()
        original = {k: id(v) for k, v in net.named_parameters()}
        state = list(net.state_dict())
        with self.assertRaises(Interrupted), partial(net):
            self.assertEqual(original, {k: id(v) for k, v in net.named_parameters()})
            self.assertEqual(state, list(net.state_dict()))
        self.assertEqual(original, {k: id(v) for k, v in net.named_parameters()})
        self.assertEqual(state, list(net.state_dict()))
