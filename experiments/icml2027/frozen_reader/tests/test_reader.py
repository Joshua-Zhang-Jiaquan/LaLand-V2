"""Only constructed tiny F2s, generated prompts and an in-memory postings oracle."""

from contextlib import contextmanager, ExitStack
from dataclasses import replace
from unittest import TestCase

import torch

from adaptive_greedy import Session as Adaptive
from cycle_four import model
from dual_greedy import Projection
from dual_greedy.f2 import F2
from frozen_reader import account, prepared
from joint_reader import Session
from joint_reader.tests.test_joint_reader import Mirror
from prepared_incremental.tests.test_prepared import generated
from prepared_inference.audit import Casts, same
from prepared_inference.replica import _stamp
from read_incremental.tests.test_session import ids


@contextmanager
def mode():
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        yield


class Checks(TestCase):
    def test_direct_emissions_and_carry(self):
        net = generated()
        original = _stamp(net)
        before = {name: value.clone() for name, value in net.state_dict().items()}
        rng = torch.get_rng_state()
        with mode(), prepared(net) as pool:
            for width in (256, 512):
                prompt = ids(512)[-width:]
                raw = F2(net)
                raw.prefill(prompt)
                with pool.reader() as reader:
                    reader.prefill(iter(prompt))
                    same(raw.state, reader.carry())
                    for i, y in enumerate(ids(35)):
                        a, b = raw.emit(), reader.emit()
                        self.assertEqual(a.logits.dtype, b.logits.dtype)
                        self.assertEqual(a.logits.shape, b.logits.shape)
                        self.assertEqual(a.logits.tobytes(), b.logits.tobytes())
                        self.assertEqual(replace(a, logits=None), replace(b, logits=None))
                        p = Projection(a, raw.vocab, (), 0.)
                        q = Projection(b, reader.vocab, (), 0.)
                        self.assertEqual(p.greedy("base"), q.greedy("base"))
                        token = y if i % 2 else p.greedy("base")
                        self.assertEqual(p.scores(token), q.scores(token))
                        raw.append(token)
                        reader.append(token)
                        self.assertEqual(raw.position, reader.position)
                        if i == 31:
                            snapshot = reader.carry()
                            same(raw.state, snapshot)
                            snapshot.last.zero_()
                            same(raw.state, reader.carry())
        same(rng, torch.get_rng_state())
        self.assertEqual(original, _stamp(net))
        same(before, dict(net.state_dict()))

    def test_joint_and_legacy_controls(self):
        net = generated()
        x, y = ids(512), ids(35)
        x[:16], x[16:32] = x[-16:], y[:16]

        def joint(reader, controls):
            out = []
            with Session(reader, x, library=Mirror(), neural_start=256,
                         targets=len(y), controls=controls) as s:
                for i, token in enumerate(y):
                    choices = s.predict()
                    self.assertEqual(choices, s.predict())
                    self.assertEqual(i + 1, s.queries)
                    self.assertEqual(choices.adaptive is None, not controls)
                    score = s.scores(token)
                    step = s.accept(token)
                    self.assertEqual((step.choices, step.scores), (choices, score))
                    out.append(step)
                self.assertTrue(out[0].exact)
                self.assertEqual(reader.position, 256 + len(y))
            return out

        def adaptive(reader):
            with Adaptive(reader, x, neural_start=256, targets=len(y)) as s:
                out = []
                for token in y:
                    s.predict()
                    out.append(s.accept(token))
                return out

        with mode(), prepared(net) as pool:
            for controls in (True, False):
                expected = joint(F2(net), controls)
                with pool.reader() as reader:
                    self.assertEqual(expected, joint(reader, controls))
            baseline = adaptive(F2(net))
            with pool.reader() as reader:
                self.assertEqual(baseline, adaptive(reader))

    def test_storage_roles_and_dispatch(self):
        net = generated()
        expected = account("tiny", 1)
        with mode(), ExitStack() as stack:
            native = F2(net)
            native.prefill(ids(256))
            native.emit()
            native.append(12)
            # The bank already exists. No prefill, address or commit cast is charged.
            with Casts(net) as recurrent:
                native.emit()
            self.assertEqual(recurrent.stats["table_casts"], 1)
            self.assertEqual(2 * recurrent.stats["weight_cast_values"],
                             expected["native_recurring_cast_output_bytes"])
            with Casts(net) as setup:
                pool = stack.enter_context(prepared(net))
            self.assertEqual(setup.stats["table_casts"], 1)
            self.assertEqual(setup.stats["weight_cast_values"], pool.layout.prepared_bf16_values)
            with pool.casts() as observed, pool.reader() as reader:
                reader.prefill(ids(256))
                for y in ids(33):
                    reader.emit()
                    reader.append(y)
            self.assertEqual((observed["weight_cast_values"], observed["table_casts"]), (0, 0))
            ref = dict(net.named_parameters())
            parts = dict(pool._replica.named_parameters())
            self.assertEqual(set(ref), set(parts))
            self.assertTrue({p.data_ptr() for p in ref.values()}.isdisjoint(
                p.data_ptr() for p in parts.values()))
            for name, p in parts.items():
                parent = net.get_submodule(name.rpartition(".")[0])
                low = name == "table.weight" or type(parent) is torch.nn.Linear
                self.assertFalse(torch.is_inference(p) or p.requires_grad)
                same(ref[name].to(torch.bfloat16 if low else torch.float32), p)
            self.assertEqual(parts["time.weight"].dtype, torch.float32)
            self.assertEqual(parts["copy_head.shift.bias"].dtype, torch.bfloat16)

    def test_limits_and_expiry(self):
        net = generated()
        with self.assertRaisesRegex(RuntimeError, "BF16"), prepared(net):
            pass
        wrong = model.make("F1", "tiny").eval()
        with mode():
            with self.assertRaisesRegex(ValueError, "F2"), prepared(wrong):
                pass
            with prepared(net) as pool:
                with pool.reader() as r:
                    self.assertEqual(r.net.cfg.max_seq, net.cfg.max_seq)
                    self.assertFalse(hasattr(r.net, "table"))
                    with self.assertRaises(AttributeError):
                        r.net.cfg.max_seq = 0
                    with self.assertRaisesRegex(RuntimeError, "overlapping"), pool.reader():
                        pass
                    with torch.autocast("cpu", enabled=False), self.assertRaisesRegex(
                        RuntimeError, "BF16"
                    ):
                        r.emit()
                    self.assertEqual(r.position, 0)
                with self.assertRaisesRegex(RuntimeError, "expired"):
                    r.emit()
                with self.assertRaisesRegex(ValueError, "text ID"), pool.reader() as failed:
                    failed.append(-1)
                with pool.reader() as fresh:
                    self.assertEqual(fresh.position, 0)
            with self.assertRaisesRegex(RuntimeError, "expired"), pool.reader():
                pass

    def test_changed_request_and_between_request(self):
        for change in ("source", "replica", "train", "replace", "new_buffer", "override"):
            net = generated()
            with self.subTest(change=change), mode(), prepared(net) as pool:
                with self.assertRaisesRegex(RuntimeError, "changed|overridden"), pool.reader():
                    if change == "source":
                        net.table.weight[0].add_(1)
                    elif change == "replica":
                        pool._replica.projection.weight.zero_()
                    elif change == "train":
                        net.refiner.train()
                    elif change == "replace":
                        net.table.weight = torch.nn.Parameter(net.table.weight.clone())
                    elif change == "new_buffer":
                        pool._replica.register_buffer("extra", torch.zeros(1))
                    else:
                        net.logits = lambda x: x
                with self.assertRaisesRegex(RuntimeError, "expired"), pool.reader():
                    pass
        net = generated()
        with mode(), prepared(net) as pool:
            with pool.reader():
                pass
            net.projection.weight.zero_()
            with self.assertRaisesRegex(RuntimeError, "changed"), pool.reader():
                pass
