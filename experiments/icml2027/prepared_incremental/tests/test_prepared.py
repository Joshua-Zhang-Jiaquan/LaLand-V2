"""Generated F2 controls only. No model files, external streams or public benchmarks."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
import gc
import unittest
from unittest.mock import patch
from weakref import ref

import torch

from cycle_four import model
from prepared_inference.audit import Casts, same
from read_incremental.tests.test_session import ids, student, tiny
from prepared_incremental import Incremental, Native, prepared


def generated():
    # Exercise the original reader's meta construction and strict assign=True
    # intake with generated ordinary CPU storage.
    source = student()
    with torch.device("meta"):
        net = model.make("F2", "tiny")
    net.load_state_dict(source.state_dict(), strict=True, assign=True)
    return net.eval()


@contextmanager
def mode():
    def start(net, x, key, incremental):
        return tiny(
            Incremental if incremental else Native, net, x, key, 256 if key in "AB" else 512
        )

    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
        patch("prepared_incremental._start", start),
    ):
        yield


def capture(s, trace):
    # Native observer on the public reference only. Keep one prediction per slot.
    emit = s.reader.emit

    def read():
        e = emit()
        trace.append((s.index.position, replace(e, logits=e.logits.copy()), s.index.lookup()))
        return e

    s.reader.emit = read
    try:
        x = ids(512)
        return list(s.teacher_forced(x[48:80])), list(s.generate(32))
    finally:
        del s.reader.emit


def verify(key, incremental):
    net = generated()
    x = ids(512)
    expected, observed = [], []
    with mode():
        rng = torch.get_rng_state().clone()
        with Casts(net) as original:
            baseline = tiny(
                Incremental if incremental else Native, net, x, key, 256 if key in "AB" else 512
            )
            before = baseline.reader.base.state
            target = capture(baseline, expected)
        with ExitStack() as stack:
            with Casts(net) as setup:
                p = stack.enter_context(prepared(net))
            layout = p.layout
            with p.casts() as casts:
                s = p.session(
                    x, key, incremental=incremental, observer=lambda *row: observed.append(row)
                )
                same(before, s.carry())
                if s.queries != dict(reader=0, query=0):
                    raise AssertionError("prefill refiner count")
                forced = list(s.teacher_forced(x[48:80]))
                generated_rows = list(s.generate(32))
                if (forced, generated_rows) != target:
                    raise AssertionError("changed decision or score")
                same(baseline.reader.base.state, s.carry())
            n = 1 if key in "AC" else 2
            work = 64 if incremental else 2048
            if (
                s.body_work != dict.fromkeys(range(len(net.body)), work)
                or s.meter["body_positions_per_layer"] != work
                or s.queries != dict(reader=2, query=n * 2)
                or s.pending
                or s.count != 64
                or s.neural_position != baseline.reader.base.position
                or s.lexical_position != 576
                or s.odds != baseline.odds
            ):
                raise AssertionError("changed work or position")
            for a, b in zip(expected, observed, strict=True):
                if (
                    a[0] != b[0]
                    or a[2] != b[2]
                    or a[1].logits.tobytes() != b[1].logits.tobytes()
                    or replace(a[1], logits=None) != replace(b[1], logits=None)
                ):
                    raise AssertionError("changed numerical trace")
        same(rng, torch.get_rng_state())
    if (
        len(observed) != 64
        or original.stats["table_casts"] != 64
        or original.stats["weight_cast_values"] <= 64 * net.cfg.text_vocab * net.cfg.embed_width
        or setup.stats["table_casts"] != 1
        or setup.stats["weight_cast_values"] != layout.prepared_bf16_values
        or casts["table_casts"]
        or casts["weight_cast_values"]
    ):
        raise AssertionError((original.stats, setup.stats, casts, layout))
    return dict(
        native=dict(original.stats),
        setup=dict(setup.stats),
        prepared=dict(casts),
        layout=asdict(layout),
    )


class Tests(unittest.TestCase):
    def test_predictions(self):
        self.assertEqual(torch.get_num_threads(), 1)
        for key in ("A", "B", "C", "D"):
            for incremental in (False, True):
                with self.subTest(key=key, incremental=incremental):
                    verify(key, incremental)

    def test_intake_and_cast_positive_controls(self):
        net = generated()
        expected = net.cfg.text_vocab * net.cfg.embed_width
        with mode():
            for inference in (False, True):
                with torch.inference_mode(inference), torch.no_grad(), Casts(net) as probe:
                    net.logits(torch.randn((1, net.cfg.d_model)))
                self.assertEqual(probe.stats["table_casts"], 1)
                self.assertEqual(
                    probe.stats["weight_cast_values"], expected + net.projection.weight.numel()
                )
            with prepared(net) as reader:
                # Tests inspect the implementation internally, callers only need layout.
                shadow = reader._replica
                before = dict(net.named_parameters())
                after = dict(shadow.named_parameters())
                self.assertEqual(set(before), set(after))
                self.assertTrue(
                    {t.data_ptr() for t in before.values()}.isdisjoint(
                        t.data_ptr() for t in after.values()
                    )
                )
                for name, part in after.items():
                    original = before[name]
                    parent = net.get_submodule(name.rpartition(".")[0])
                    dtype = (
                        torch.bfloat16
                        if (isinstance(parent, torch.nn.Linear) or name == "table.weight")
                        else torch.float32
                    )
                    self.assertEqual(part.dtype, dtype)
                    self.assertFalse(part.requires_grad)
                    same(original.to(dtype), part)
                self.assertEqual(
                    reader.layout.source_storage_bytes, sum(t.numel() * 4 for t in before.values())
                )
                self.assertEqual(
                    reader.layout.additional_storage_bytes,
                    sum(t.untyped_storage().nbytes() for t in after.values()),
                )

    def test_no_observer_interleaving_and_trace_isolation(self):
        net = generated()

        def corrupt(pos, e, posts):
            e.logits.fill(float("nan"))

        with mode(), prepared(net) as reader:
            x = ids(512)
            a = reader.session(x, "B", incremental=True)
            b = reader.session(x, "B", incremental=True, observer=corrupt)
            for i in range(33):
                self.assertEqual(next(a.generate(1)), next(b.generate(1)))
            self.assertFalse(a.body_work)
            self.assertEqual(b.body_work, dict.fromkeys(range(len(net.body)), 33))
            self.assertEqual(a.queries, b.queries)
            self.assertEqual(a.queries, dict(reader=2, query=4))
            self.assertEqual(a.meter, b.meter)
            self.assertTrue(a.pending)
            local = a.carry()
            local.last.fill_(float("nan"))
            same(a.carry(), b.carry())
            with self.assertRaises(ValueError):
                next(a.teacher_forced([-1]))

    def test_expiry_even_with_pending_iterator(self):
        net = generated()
        with mode():
            with prepared(net) as reader:
                watch = ref(reader._replica)
                s = reader.session(ids(512), "C", incremental=False)
                stream = s.generate(3)
                next(stream)
            gc.collect()
            self.assertIsNone(watch())
            with self.assertRaisesRegex(RuntimeError, "expired"):
                next(stream)
            with self.assertRaisesRegex(RuntimeError, "expired"):
                reader.session(ids(512), "D", incremental=True)

    def test_stale(self):
        for role in ("master", "replica", "rebind", "training"):
            net = generated()
            with self.subTest(role=role), mode(), prepared(net) as reader:
                s = reader.session(ids(512), "A", incremental=True)
                next(s.generate(1))
                if role == "master":
                    net.table.weight[0].add_(1)
                elif role == "replica":
                    reader._replica.projection.weight.zero_()
                elif role == "rebind":
                    net.table.weight = torch.nn.Parameter(net.table.weight.clone())
                else:
                    net.refiner.train()
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    next(s.generate(1))
                with self.assertRaisesRegex(RuntimeError, "expired"):
                    next(s.generate(1))

    def test_precision_and_role_guards(self):
        net = generated()
        with self.assertRaisesRegex(RuntimeError, "BF16"), prepared(net):
            pass
        with (
            torch.inference_mode(),
            torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
            prepared(net) as reader,
        ):
            with self.assertRaisesRegex(ValueError, "prefix"):
                reader.session(ids(512), "A", incremental=True)
        wrong = model.make("F1", "tiny").eval()
        with mode():
            with self.assertRaisesRegex(ValueError, "F2"), prepared(wrong):
                pass
            with self.assertRaisesRegex(RuntimeError, "versioned"), prepared(student()):
                pass
            with prepared(net) as reader:
                s = reader.session(ids(512), "A", incremental=True)
                for option in (dict(enabled=False), dict(dtype=torch.bfloat16, cache_enabled=True)):
                    with (
                        torch.autocast("cpu", **option),
                        self.assertRaisesRegex(RuntimeError, "BF16"),
                    ):
                        next(s.generate(1))
                self.assertEqual(s.count, 0)
                with self.assertRaises(ValueError):
                    reader.session(ids(512), "A", incremental=1)
            handle = net.refiner.register_forward_hook(lambda *_: None)
            try:
                with self.assertRaisesRegex(RuntimeError, "hooks"), prepared(net):
                    pass
            finally:
                handle.remove()


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            {name: verify("D", i) for name, i in (("original", False), ("incremental", True))},
            indent=2,
        )
    )
