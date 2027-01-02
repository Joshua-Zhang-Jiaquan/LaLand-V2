"""Generated tiny CPU checks for exact arithmetic and activation lifetime."""

from contextlib import contextmanager
from functools import partial
import sys
from types import FunctionType, SimpleNamespace
from unittest import TestCase

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from confirmation_training.binding import bind
from decoder_refresh import Engine as Refresh, _Cast
from decoder_refresh.tests.test_refresh import _restart, _row
from decoder_replay.tests.test_replay import awkward, generated, reference, student
from decoder_unit.unit import _args
from down_reuse import Engine, _Linear
import replay_row
from replay_row.tests.test_row import fixture, step
from stream_cast.replay import exact
from training.train import optimizer


def cuts(net, row=0):
    # Every cut has distinct values, including cuts with the same validity mask.
    result = []
    for i in range(4):
        case = (i + row) % 2
        c = generated(net, case)
        c = c._replace(x=c.x + (1 + i + 4*row)/16, upstream=c.upstream * (.25 - i))
        result.append((case, awkward(c) if i % 2 else c))
    return result


def exercise(engine, data):
    def unexpected(*args):
        raise AssertionError("escaped saved tensor into the surrounding checkpoint")

    with (engine.row() as lease, torch.no_grad(),
          torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
          torch.autograd.graph.saved_tensors_hooks(unexpected, unexpected)):
        result = [engine.initial(lease, i, *_args(c[:-1])) for i, (_, c) in enumerate(data)]
        for i in (1, 3, 0, 2):
            c = data[i][1]
            result[i] += engine.backward(lease, i, *_args(c[:-1]), c.upstream)
    return result


class Products(TorchDispatchMode):
    def __init__(self, engine):
        super().__init__()
        self.payloads = {b.down.payload.data_ptr() for b in engine._replay.body.body}
        self.forward = self.dx = self.mm = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default:
            self.mm += 1
            b = args[1]
            if b.data_ptr() in self.payloads:
                self.forward += int(b.shape == (64, 32))
                self.dx += int(b.shape == (32, 64))
        return func(*args, **(kwargs or {}))


class Down(TestCase):
    def test_linear_strided_cotangent_and_per_use_fp32_cast(self):
        g = torch.Generator().manual_seed(42)
        w = torch.randn((32, 64), generator=g, requires_grad=True)
        payload = w.detach().bfloat16()
        for j in (1, 2):
            x = torch.randn((1, 2, 32, 64), generator=g).bfloat16().requires_grad_()
            dy = torch.randn((1, 2, 32, 32, j+1), generator=g).bfloat16()[..., j]
            self.assertFalse(dy.is_contiguous())
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                native = F.linear(x, w)
                reused = _Linear.apply(x, _Cast.apply(w, payload), native.detach().clone())
            expected = torch.autograd.grad(native, (x, w), dy)
            actual = torch.autograd.grad(reused, (x, w), dy)
            exact((native, *expected), (reused, *actual), "BF16 output and input/master VJPs")
            self.assertEqual(tuple(t.dtype for t in actual), (torch.bfloat16, torch.float32))
            self.assertFalse(any(t.requires_grad for t in actual))

    def test_decoder_order_byte_parity_and_omitted_products(self):
        net = student()
        records = [cuts(net, j) for j in (0, 1)]
        expected = [[reference(net, cut, case) for case, cut in row] for row in records]
        rng = torch.get_rng_state()
        base, trial = Refresh(net), Engine(net)
        fired = []
        handles = [p.register_hook(lambda g: fired.append(True)) for p in trial.parameters]
        try:
            with Products(base) as left:
                controls = [_row(base, row) for row in records]
            with Products(trial) as right:
                actual = [exercise(trial, row) for row in records]
        finally:
            for handle in handles:
                handle.remove()
        exact(actual, expected, "native output, mass, all four inputs and all 29 masters")
        exact(actual, controls, "refreshed decoder")
        self.assertEqual((left.forward, right.forward, left.dx, right.dx), (64, 32, 32, 32))
        self.assertEqual(left.mm - right.mm, 32)
        self.assertEqual(fired, [])
        self.assertEqual(trial.counts(), base.counts())
        self.assertTrue(all(p.grad is None for p in trial.parameters))
        self.assertTrue(all(v.dtype == torch.float32 for row in actual for cut in row for v in cut[6:]))
        live = [v for row in actual for cut in row for v in cut]
        self.assertTrue(all(not v.requires_grad for v in live))
        outputs = {v.untyped_storage().data_ptr() for v in live}
        self.assertEqual(len(live), len(outputs))
        owner = (*trial.parameters, trial._stage, trial._slots, *trial._replay.static)
        self.assertTrue(outputs.isdisjoint(v.untyped_storage().data_ptr() for v in owner))
        exact(torch.get_rng_state(), rng, "engine changed RNG")

    def test_id_lease_and_stale_inputs(self):
        net = student()
        row = cuts(net)
        first, other = (row[i][1] for i in (0, 1))
        args = _args(first[:-1])
        for case in ("reorder", "partial", "early", "foreign", "bool", "repeated", "changed"):
            engine = Engine(net)
            with self.subTest(case), self.assertRaises(ValueError), engine.row() as lease, torch.no_grad():
                engine.initial(lease, 1 if case == "reorder" else 0, *args)
                if case == "early":
                    engine.backward(lease, 0, *args, first.upstream)
                if case == "partial":
                    continue
                for i, (_, c) in enumerate(row[1:], 1):
                    engine.initial(lease, i, *_args(c[:-1]))
                if case == "repeated":
                    engine.backward(lease, 0, *args, first.upstream)
                engine.backward(object() if case == "foreign" else lease,
                                False if case == "bool" else 0,
                                *(_args(other[:-1]) if case == "changed" else args), first.upstream)
                self.fail("invalid operation accepted")
            with self.assertRaises(ValueError), engine.row():
                pass
        engine = Engine(net)
        with engine.row() as lease, torch.no_grad():
            for i, (_, c) in enumerate(row):
                engine.initial(lease, i, *_args(c[:-1]))
            for i, (_, c) in enumerate(row):
                engine.backward(lease, i, *_args(c[:-1]), c.upstream)
        with self.assertRaisesRegex(ValueError, "lease"), engine.row(), torch.no_grad():
            engine.initial(lease, 0, *args)

    def test_mutation_and_scope_guards(self):
        net = student()
        row = cuts(net)
        args = _args(row[0][1][:-1])
        for case in ("master", "cast", "slot", "replacement", "stage"):
            engine = Engine(net)
            with self.subTest(case), self.assertRaises(ValueError), engine.row() as lease, torch.no_grad():
                engine.initial(lease, 0, *args)
                if case == "replacement":
                    engine._slots = engine._slots.clone()
                else:
                    value = dict(master=net.body[0].down.weight, cast=engine._down[0].payload,
                                 slot=engine._slots[0], stage=engine._stage)[case]
                    value.add_(0)
                engine.initial(lease, 1, *_args(row[1][1][:-1]))
                self.fail("mutation accepted")
            self.assertIsNone(engine._lease)
            self.assertFalse(engine._records)
            self.assertEqual(engine.counts()["rows"], 0)
        with self.assertRaises(ValueError):
            Engine(student("D1"))
        engine = Engine(net)
        with (self.assertRaises(ValueError), engine.row() as lease, torch.no_grad(),
              torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True)):
            engine.initial(lease, 0, *args)


class _IndexedRow(replay_row._Row):
    """Carry the caller's actual index into the two engine visits in this test only."""

    def __init__(self, session):
        super().__init__(session)
        self.raw = self.engine
        self.engine = SimpleNamespace(parameters=self.raw.parameters)
        self._scope = self.raw.row()
        self._token = self._scope.__enter__()

    def visit(self, i, cut):
        self.engine.initial = partial(self.raw.initial, self._token, i)
        return super().visit(i, cut)

    def derivative(self, i):
        super().derivative(i)
        self.engine.backward = partial(self.raw.backward, self._token, i)

    def release(self):
        try:
            self._scope.__exit__(*sys.exc_info())
        finally:
            super().release()


def _active():
    # _Row occurs inside the nested row function. bind() permits direct names
    # only, so bind just this function's private globals for the generated test.
    fn = replay_row.Session.active.__wrapped__
    if fn.__closure__ or fn.__globals__["_Row"] is not replay_row._Row:
        raise ValueError("changed row binding")
    return contextmanager(FunctionType(fn.__code__, dict(fn.__globals__, _Row=_IndexedRow)))


class _Trial(replay_row.Session):
    __init__ = bind(replay_row.Session.__init__, Engine=Engine)
    active = _active()


class _Control(replay_row.Session):
    __init__ = bind(replay_row.Session.__init__, Engine=Refresh)


class Optimizer(TestCase):
    def test_generated_two_updates_and_serialized_resume(self):
        a, b = student(), student()
        oa, ob = optimizer(a, False), optimizer(b, False)
        control, trial = _Control(a), _Trial(b)
        data = fixture(1)
        original_keys = tuple(b.state_dict())
        exact(step(a, oa, control, data, 1), step(b, ob, trial, data, 1),
              "first streamed update and row gradients")
        saved, resume = _restart(b, ob)
        restored = _Trial(saved)
        expected = step(a, oa, control, data, 2)
        exact(step(b, ob, trial, data, 2), expected, "post-AdamW second update")
        exact(step(saved, resume, restored, data, 2), expected,
              "restart, local gradients, clipping, weights and moments")
        self.assertEqual(tuple(b.state_dict()), original_keys)
        self.assertEqual(control.engine.counts(), trial.engine.counts())
        self.assertEqual(trial.engine.counts(), dict(rows=8, initial=32, backward=32, refreshes=128))
        self.assertEqual(restored.engine.counts()["rows"], 4)
        self.assertFalse({"one_row", "prepare", "denoise"} & vars(b).keys())
        self.assertIsNone(trial.engine._lease)
