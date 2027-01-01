"""Generated, single-thread CPU tests. No model files or external inputs."""

from collections import Counter
from unittest import TestCase
from unittest.mock import patch
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import architecture
import model as block
import teacher_cast as cache


def _make(*, research=False):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        net = (architecture.build_model(architecture.preset("tiny")) if research
               else block.LaLaLanD(block.tiny(True)))
        ids = torch.randint(0, 32, (1, 8192 + 32))
    return net.eval().requires_grad_(False), ids


def _bf16():
    return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)


def _reference(net, ids):
    with _bf16():
        return architecture.extract_teacher(net, ids)


def _run(net, ids):
    with _bf16():
        return cache.extract_teacher(net, ids)


class _Casts(TorchDispatchMode):
    """Count actual FP32 to BF16 conversions from eligible source storage only."""

    def __init__(self, net):
        super().__init__()
        self.masters = {
            getattr(layer, k).weight.data_ptr()
            for layer in net.encoder for k in ("qkv", "out", "gate_up", "down")
        }
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype):
            x = args[0]
            if (x.dtype == torch.float32 and result.dtype == torch.bfloat16
                    and x.data_ptr() in self.masters):
                self.counts[x.data_ptr()] += 1
        return result


class TestTeacherCast(TestCase):
    def same(self, a, b):
        self.assertEqual(a.dtype, b.dtype)
        self.assertEqual(a.shape, b.shape)
        self.assertTrue(torch.equal(a.contiguous().view(torch.uint8),
                                    b.contiguous().view(torch.uint8)))

    def test_three_cuts_match_original_and_persist(self):
        for research in (False, True):
            with self.subTest(research=research):
                net, ids = _make(research=research)
                saved = {k: p.clone() for k, p in net.state_dict().items()}
                params = [(id(p), p._version, p.data_ptr()) for p in net.parameters()]
                original = ids.clone()
                rng = torch.get_rng_state()
                with _Casts(net) as baseline:
                    expected = _reference(net, ids)
                with _Casts(net) as treatment:
                    result = _run(net, ids)
                self.same(result, expected)
                self.assertEqual(result.dtype, torch.bfloat16)
                self.assertTrue(bool(torch.isfinite(result).all()))
                self.assertFalse(result.requires_grad or result.is_inference())
                self.assertEqual(len(baseline.masters), 8)
                self.assertEqual(baseline.counts, {p: 3 for p in baseline.masters})
                self.assertEqual(treatment.counts, {p: 1 for p in baseline.masters})
                self.same(original, ids)
                self.same(rng, torch.get_rng_state())
                self.assertEqual(list(saved), list(net.state_dict()))
                for name, p in net.state_dict().items():
                    self.same(p, saved[name])
                self.assertEqual(params, [(id(p), p._version, p.data_ptr()) for p in net.parameters()])
                self.assertTrue(all(p.grad is None and not p.requires_grad for p in net.parameters()))
                self.assertFalse(any(m.training for m in net.modules()))
                # A normal detached result must be usable by student autograd.
                source = torch.zeros_like(result[:, :32], dtype=torch.float32, requires_grad=True)
                (source * result[:, :32]).sum().backward()
                self.same(source.grad, expected[:, :32].float())

    def test_carry_isolation_and_fresh_next_row(self):
        net, ids = _make()
        x = ids[:, :4128]
        first = _run(net, x)
        other = x.clone()
        other[:, 4096:] = (x[:, 4096:] + 1) % 32
        second = _run(net, other)
        self.same(second, _reference(net, other))
        self.same(first[:, :4096], second[:, :4096])
        self.assertFalse(torch.equal(first[:, 4096:], second[:, 4096:]))
        # Emulate an externally reloaded weight between independent calls.
        net.encoder[0].down.weight.fill_(1)
        third = _run(net, x)
        self.same(third, _reference(net, x))
        self.assertFalse(torch.equal(first, third))

    def test_local_copies_are_cleared_even_on_error(self):
        net, ids = _make()
        original = cache._Layer.prepare
        for fail in (False, True):
            views, refs = [], []

            def inspect(layer, src):
                original(layer, src)
                views.append(layer)
                refs.append(weakref.ref(layer.qkv.keywords["weight"]))
                if fail:
                    raise RuntimeError("interrupted row")

            with patch.object(cache._Layer, "prepare", inspect):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "interrupted row"):
                        _run(net, ids[:, :32])
                else:
                    _run(net, ids[:, :32])
            self.assertTrue(views)
            self.assertTrue(all(getattr(v, k) is None for v in views for k in cache._NAMES))
            self.assertTrue(all(ref() is None for ref in refs))
        self.same(_run(net, ids[:, :32]), _reference(net, ids[:, :32]))

    def test_mutations_during_extraction_rejected(self):
        net, ids = _make()
        original = cache._Layer.__call__

        def altered(layer, *args):
            result = original(layer, *args)
            net.encoder[0].qkv.weight.add_(0)
            return result

        with patch.object(cache._Layer, "__call__", altered):
            with self.assertRaisesRegex(ValueError, "changed during"):
                _run(net, ids[:, :32])

    def test_wrong_context_and_inputs(self):
        net, ids = _make()
        x = ids[:, :32]
        with self.assertRaises(ValueError):
            cache.extract_teacher(net, x)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
            with self.assertRaises(ValueError):
                cache.extract_teacher(net, x)
        with torch.inference_mode(), self.assertRaises(ValueError):
            _run(net, x)
        for invalid in (x.int(), x[0], x.expand(2, -1), x[:, :-1], x[:, :0],
                        torch.full_like(x, -1), torch.full_like(x, net.cfg.text_vocab)):
            with self.assertRaises(ValueError):
                _run(net, invalid)

    def test_rejects_noncanonical_teacher(self):
        net, ids = _make()
        ids = ids[:, :32]
        wrong = block.LaLaLanD(block.tiny(False)).eval().requires_grad_(False)
        with self.assertRaises(ValueError):
            _run(wrong, ids)
        net.encoder[0].train()
        with self.assertRaises(ValueError):
            _run(net, ids)
        net.eval()
        handle = net.encoder[0].qkv.register_forward_hook(lambda *args: None)
        with self.assertRaises(ValueError):
            _run(net, ids)
        handle.remove()
        net.encoder[0].qkv.weight.requires_grad_(True)
        with self.assertRaises(ValueError):
            _run(net, ids)
        net.requires_grad_(False)
        net.encoder[0].qkv.weight.grad = torch.zeros_like(net.encoder[0].qkv.weight)
        with self.assertRaises(ValueError):
            _run(net, ids)
        net.zero_grad(set_to_none=True)
        net.encoder[1].qkv.weight = net.encoder[0].qkv.weight
        with self.assertRaises(ValueError):
            _run(net, ids)
        with self.assertRaises(ValueError):
            _run(_make()[0].bfloat16(), ids)

    def test_pilot_projection_geometry_without_materializing_weights(self):
        with torch.device("meta"):
            pilot = block.LaLaLanD(block.pilot(True))
        weights = [getattr(layer, k).weight for layer in pilot.encoder for k in cache._NAMES]
        self.assertEqual(len(weights), 80)
        self.assertEqual(sum(w.numel() for w in weights), 98_304_000)
