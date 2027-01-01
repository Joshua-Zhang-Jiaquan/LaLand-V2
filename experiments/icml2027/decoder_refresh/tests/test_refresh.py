"""Generated tiny CPU checks. No checkpoint or training data files."""

from collections import Counter
from io import BytesIO
from unittest import TestCase

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from confirmation_training.binding import bind
from decoder_refresh import Engine
from decoder_replay.tests.test_replay import awkward, generated, reference, student
from decoder_unit.unit import _args
from replay_row import Session
from replay_row.tests.test_row import fixture, step
from stream_cast.replay import exact
from training.train import optimizer


class _Trial(Session):
    # Change only the private constructor lookup, keeping Session's row semantics.
    __init__ = bind(Session.__init__, Engine=Engine)


class _Copies(TorchDispatchMode):
    """Observe conversions from actual master storage, excluding setup."""

    def __init__(self, engine):
        super().__init__()
        self.src = {t.data_ptr() for t in engine._sources}
        self.copies, self.extra = Counter(), Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func is torch.ops.aten.copy_.default:
            dst, src = args[:2]
            if src.data_ptr() in self.src and dst.dtype == torch.bfloat16:
                self.copies[src.data_ptr(), dst.data_ptr()] += 1
        if (func is torch.ops.aten._to_copy.default and kw.get("dtype") == torch.bfloat16
                and args[0].data_ptr() in self.src):
            self.extra[args[0].data_ptr()] += 1
        return func(*args, **kw)


def _inputs(net, swap=False):
    cuts = []
    for i in range(4):
        case = (i + int(swap)) % 2
        cut = generated(net, case)
        cut = cut._replace(upstream=cut.upstream * (0.125, -1., 1.25, -0.5)[i])
        cuts.append((case, awkward(cut) if i % 2 else cut))
    return cuts


def _row(engine, cuts):
    def unexpected(*args):
        raise AssertionError("escaped into outer saved-tensor hooks")

    engine.check()
    records = []
    with (torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
          torch.autograd.graph.saved_tensors_hooks(unexpected, unexpected)):
        for _, cut in cuts:
            records.append(engine.initial(*_args(cut[:-1])))
        for i in reversed(range(len(cuts))):
            _, cut = cuts[i]
            records[i] += engine.backward(*_args(cut[:-1]), cut.upstream)
    engine.check()
    return records


def _restart(net, opt):
    with BytesIO() as stream:
        torch.save((net.state_dict(), opt.state_dict()), stream)
        stream.seek(0)
        weights, moments = torch.load(stream, map_location="cpu", weights_only=True)
    other = student()
    other.load_state_dict(weights, strict=True)
    restored = optimizer(other, False)
    restored.load_state_dict(moments)
    return other, restored


class DecoderRefresh(TestCase):
    def test_byte_parity_per_use_and_refresh_count(self):
        net = student()
        rows = [_inputs(net, swap) for swap in (False, True)]
        expected = [[reference(net, cut, case) for case, cut in row] for row in rows]
        original = tuple(net.body.parameters()) + tuple(net.final.parameters())
        before = torch.get_rng_state()
        calls = []
        handles = [p.register_hook(lambda g: calls.append(True)) for p in original]
        try:
            engine = Engine(net)
            self.assertEqual(len(engine.parameters), 29)
            self.assertTrue(all(p is q for p, q in zip(engine.parameters, original, strict=True)))
            self.assertEqual(len(engine._payloads), 16)
            with _Copies(engine) as meter:
                actual = [_row(engine, row) for row in rows]
            self.assertEqual(meter.extra, {})
            self.assertEqual(meter.copies, {
                (p.data_ptr(), q.data_ptr()): 2
                for p, q in zip(engine._sources, engine._payloads, strict=True)
            })
            self.assertEqual(engine.counts(), dict(rows=2, initial=8, backward=8, refreshes=32))
            exact(actual, expected, "all hidden states, masses and per-use VJPs")
            self.assertEqual(calls, [])
            self.assertTrue(all(t.grad is None for t in original))
            self.assertTrue(all(len(cut) == 6 + len(original)
                                and all(t.dtype == torch.float32 for t in cut[6:])
                                for row in actual for cut in row))
            live = [v for row in actual for cut in row for v in cut]
            private = (*original, *engine._payloads, *engine._replay.static)
            self.assertTrue(all(not v.requires_grad and v.grad_fn is None for v in live))
            storage = {v.untyped_storage().data_ptr() for v in live}
            self.assertEqual(len(storage), len(live))
            self.assertTrue(storage.isdisjoint(v.untyped_storage().data_ptr() for v in private))
            exact(torch.get_rng_state(), before, "engine changed RNG")
        finally:
            for handle in handles:
                handle.remove()

    def test_full_streamed_updates_and_serialized_restart(self):
        # Same generated plain, linked and empty-loss segments as replay_row.
        a, b = student(), student()
        oa, ob = optimizer(a, False), optimizer(b, False)
        control, trial = Session(a), _Trial(b)
        sample = fixture(1)
        exact(step(a, oa, control, sample, 1), step(b, ob, trial, sample, 1),
              "first update including row gradients, clip, weights and AdamW")
        self.assertEqual(trial.engine.counts(), dict(rows=4, initial=16, backward=16, refreshes=64))
        c, oc = _restart(b, ob)
        restarted = _Trial(c)
        saved = tuple(t.clone() for t in trial.engine._payloads)
        expected = step(a, oa, control, sample, 2)
        exact(step(b, ob, trial, sample, 2), expected, "live post-AdamW refresh")
        exact(step(c, oc, restarted, sample, 2), expected, "restored second update")
        self.assertTrue(any(not torch.equal(x, y)
                            for x, y in zip(saved, trial.engine._payloads, strict=True)))
        self.assertEqual(control.counts(), trial.counts())
        self.assertEqual(trial.engine.counts(), dict(rows=8, initial=32, backward=32, refreshes=128))

    def test_in_place_restore_and_expired_inputs(self):
        net = student()
        engine = Engine(net)
        row = _inputs(net)
        before = _row(engine, row)
        weight = net.body[0].qkv.weight
        saved = weight.detach().clone()
        with torch.no_grad():
            weight.zero_()
        changed = _row(engine, row)
        self.assertFalse(torch.equal(before[1][0], changed[1][0]))
        with torch.no_grad():
            weight.copy_(saved)
        exact(_row(engine, row), before, "in-place restore before next row")
        engine.check()
        with torch.no_grad():
            weight.add_(0)
            with self.assertRaisesRegex(ValueError, "unchanged"):
                engine.initial(*_args(row[0][1][:-1]))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            engine.check()

    def test_unsafe_mutation_and_tied_parameters(self):
        net = student()
        net.body[1].qkv.weight = torch.nn.Parameter(net.body[0].qkv.weight.detach())
        with self.assertRaises(ValueError):
            Engine(net)
        for source in ("projection", "norm", "payload"):
            net = student()
            engine = Engine(net)
            cut = generated(net, 1)
            victim = {"projection": net.body[0].qkv.weight, "norm": net.final.weight,
                      "payload": engine._payloads[0]}[source]
            with torch.no_grad():
                engine.initial(*_args(cut[:-1]))
                victim.add_(0)
                with self.assertRaisesRegex(ValueError, "unchanged"):
                    engine.initial(*_args(cut[:-1]))
            with self.assertRaisesRegex(ValueError, "unavailable"):
                engine.check()
        engine = Engine(net)
        layer = engine._replay.body.body[0].qkv
        layer.payload = layer.payload.clone()
        with self.assertRaisesRegex(ValueError, "payload binding"):
            engine.check()
        engine = Engine(net)
        net.final.weight = torch.nn.Parameter(net.final.weight.detach())
        with self.assertRaises(ValueError):
            engine.check()

    def test_wrong_order_shape_and_interrupted_row(self):
        with self.assertRaises(ValueError):
            Engine(student("D1"))
        net = student()
        cut = generated(net, 1)
        args = _args(cut[:-1])
        for invalid in ("early", "extra", "dtype", "partial"):
            engine = Engine(net)
            with self.assertRaises(ValueError):
                with torch.no_grad():
                    if invalid == "early":
                        engine.backward(*args, cut.upstream)
                    elif invalid == "extra":
                        for _ in range(5):
                            engine.initial(*args)
                    elif invalid == "dtype":
                        engine.initial(args[0].bfloat16(), *args[1:])
                    else:
                        engine.initial(*args)
                engine.check()
            self.assertEqual(engine.counts()["rows"], 0)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                engine.check()
