"""Generated tiny CPU derivatives only. No training integration or device probing."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from architecture.decoder import causal_layer
from decoder_graph.body import Cut
from decoder_replay import Engine
from decoder_unit.unit import _args, sample
from state_device import Candidate
from stream_cast.replay import exact
from training.train import optimizer


def student(arm="D2"):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        return Candidate(arm=arm, size="tiny", mode="cpu_mirror",
                         device=torch.device("cpu"), width=256).make()


def generated(net, case):
    shell = SimpleNamespace(parameters=net.body.parameters, cfg=net.cfg, width=64)
    return sample(shell, case)


def reference(net, cut, case):
    """Original two-mask layers and the student's own parameter leaves."""
    leaves = tuple(t.detach().requires_grad_(True) for t in cut[:4])
    x, state, k, v = leaves
    offset = min(131072, net.cfg.max_seq) - 64 if case else 0
    seen = torch.tensor([3, 3] if case else [0, 2])
    ok = (torch.arange(48)[None] < seen[:, None] * 16)[None]
    bg = torch.tensor([[offset, offset + 32]]) - ok.sum(-1)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for layer in net.body:
            x, _, mass = causal_layer(layer, x, (cut.cos, cut.sin), (state, k, v, ok, bg))
        hidden = net.final(x)
    gradients = torch.autograd.grad(
        hidden, (*leaves, *net.body.parameters(), *net.final.parameters()), cut.upstream
    )
    return (hidden.detach(), mass.detach(), *gradients)


def call(engine, cut, *, autocast=True):
    def unexpected(*args):
        raise AssertionError("escaped into the enclosing saved tensor hook")

    x, rot, bank = _args(cut[:-1])
    with (torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast,
                                         cache_enabled=False),
          torch.autograd.graph.saved_tensors_hooks(unexpected, unexpected)):
        result = (*engine.initial(x, rot, bank), *engine.backward(x, rot, bank, cut.upstream))
    return result


def awkward(cut):
    # Storage offset 1 and innermost stride 2 for every field, including masks.
    return Cut(*(torch.stack((x, x), dim=-1)[..., 1] for x in cut))


class DecoderReplay(unittest.TestCase):
    def test_explicit_adjoint_ownership_and_reordered_calls(self):
        net = student()
        a, b = (generated(net, i) for i in (0, 1))
        before = torch.get_rng_state()
        engine = Engine(net)
        x, rot, bank = _args(a[:-1])
        original = reference(net, a, 0)
        other = reference(net, b, 1)
        with torch.no_grad():
            first = engine.initial(x, rot, bank)
            second = call(engine, awkward(b), autocast=False)
            last = engine.backward(x, rot, bank, a.upstream.contiguous())
        exact((*first, *last), original, "initial A, unrelated B, then derivative A")
        exact(second, other, "strided B")
        live = (*first, *last, *second)
        self.assertTrue(all(not t.requires_grad and t.grad_fn is None for t in live))
        storage = {t.untyped_storage().data_ptr() for t in live}
        self.assertEqual(len(storage), len(live))
        self.assertTrue(all(t.untyped_storage().data_ptr() not in storage
                            for t in (*engine.parameters, *a, *b, *engine._replay.static)))
        changed = b._replace(upstream=-b.upstream)
        exact(call(engine, changed), reference(net, changed, 1), "changed upstream")
        second[0].zero_()
        second[-1].zero_()
        exact(call(engine, b), other, "fresh result after caller writes")
        exact(before, torch.get_rng_state(), "RNG changed")
        engine.check()

    def test_mirrors_read_in_place_updates_and_restore(self):
        net = student()
        masters = (*net.body.parameters(), *net.final.parameters())
        original = tuple(vars(net))
        engine = Engine(net)
        self.assertEqual(original, tuple(vars(net)))
        mirrors = tuple(engine._replay.body.parameters())
        for p, q, alias in zip(masters, engine.parameters, mirrors, strict=True):
            self.assertIs(p, q)
            self.assertIsNot(p, alias)
            self.assertEqual(p.data_ptr(), alias.data_ptr())
        cut = generated(net, 1)
        initial = call(engine, cut)
        saved = [p.detach().clone() for p in masters]
        opt = optimizer(net, False)
        for param, grad in zip(masters, initial[6:], strict=True):
            param.grad = grad
        opt.step()
        opt.zero_grad(set_to_none=True)
        engine.check()
        changed = call(engine, cut)
        exact(changed, reference(net, cut, 1), "updated mirrors")
        self.assertFalse(torch.equal(initial[0], changed[0]))
        self.assertFalse(torch.equal(initial[2], changed[2]))
        with torch.no_grad():
            for p, value in zip(masters, saved, strict=True):
                p.copy_(value)
        engine.check()
        exact(call(engine, cut), initial, "in-place restoration")

    def test_neither_parameter_hooks_nor_input_edges(self):
        net = student()
        b = generated(net, 1)
        expected = reference(net, b, 1)
        cut = Cut(*(t.detach().requires_grad_(True) if i < 4 else t for i, t in enumerate(b)))
        calls = []
        tokens = [p.register_hook(lambda grad: calls.append(True))
                  for p in (*net.body.parameters(), *net.final.parameters(), *cut[:4])]
        try:
            engine = Engine(net)
            exact(call(engine, cut), expected, "private VJP")
            self.assertEqual(calls, [])
            self.assertTrue(all(p.grad is None for p in (*engine.parameters, *cut[:4])))
        finally:
            for token in tokens:
                token.remove()

    def test_guards(self):
        with self.assertRaises(ValueError):
            Engine(student("D1"))
        tied = student()
        tied.body[1].gamma = nn.Parameter(tied.body[0].gamma.detach())
        with self.assertRaises(ValueError):
            Engine(tied)
        net = student()
        engine = Engine(net)
        b = generated(net, 1)
        x, rot, bank = _args(b[:-1])
        with self.assertRaises(ValueError):
            engine.initial(x, rot, bank)
        with torch.no_grad():
            for altered in (b._replace(keys=b.keys.float()), b._replace(sin=b.sin[..., :-1]),
                            b._replace(upstream=b.upstream.bfloat16())):
                with self.assertRaises(ValueError):
                    call(engine, altered)
            net.final.weight.set_(net.final.weight.detach().clone())
        with self.assertRaises(ValueError):
            engine.check()
        other = student()
        fresh = Engine(other)
        other.final.weight = nn.Parameter(other.final.weight.detach())
        with self.assertRaises(ValueError):
            fresh.check()
