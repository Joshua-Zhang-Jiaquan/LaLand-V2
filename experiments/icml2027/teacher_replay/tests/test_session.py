"""Generated tiny CPU mirrors. CUDA graph safety still needs an independent device trial."""

from unittest import TestCase
from unittest.mock import patch

import torch

import architecture
import model
import teacher_cast
from teacher_replay import Session


def _fixture(research=False):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        teacher = (architecture.build_model(architecture.preset("tiny")) if research
                   else model.LaLaLanD(model.tiny(True)))
        rows = torch.randint(0, teacher.cfg.text_vocab, (2, 12288), dtype=torch.long)
    return teacher.eval().requires_grad_(False), rows[:1], rows[1:]


def _bf16():
    return torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)


def _run(session, net, ids):
    with _bf16():
        return session(net, ids)


class TestTeacherReplay(TestCase):
    def same(self, got, expected):
        self.assertEqual(got.shape, expected.shape)
        self.assertEqual(got.dtype, expected.dtype)
        self.assertTrue(torch.equal(got.contiguous().view(torch.uint8),
                                    expected.contiguous().view(torch.uint8)))

    def test_two_rows_reset_and_target_ownership(self):
        for research in (False, True):
            with self.subTest(research=research):
                net, a, b = _fixture(research)
                rows = [a.clone(), b.clone()]
                state = {k: t.clone() for k, t in net.state_dict().items()}
                rng = torch.get_rng_state()
                with _bf16():
                    expected = [architecture.extract_teacher(net, row) for row in rows]
                    for row, target in zip(rows, expected, strict=True):
                        self.same(teacher_cast.extract_teacher(net, row), target)

                with Session(net) as session:
                    one = _run(session, net, a)
                    self.same(one, expected[0])
                    # Poison all staging values in place. Subsequent rows must
                    # overwrite every live input before any continuation reads it.
                    for cached, _ in session._weights():
                        cached.fill_(float("nan"))
                    for carry in session._past:
                        carry.fill_(float("nan"))
                    session._blocks.fill_(-1)
                    session._offset.fill_(999999)
                    two = _run(session, net, b)
                    again = _run(session, net, a)
                    self.assertEqual(session.counts(),
                                     dict(rows=3, first=3, continuations=6, replays=0))
                    self.assertEqual(len({x.data_ptr() for x in (one, two, again)}), 3)
                    self.assertFalse(torch.equal(one, two))
                for got, target in zip((one, two, again), (*expected, expected[0]), strict=True):
                    self.same(got, target)
                    self.assertTrue(got.is_contiguous() and bool(got.isfinite().all()))
                    self.assertEqual(got.dtype, torch.bfloat16)
                    self.assertFalse(got.requires_grad or got.is_inference())
                self.same(a, rows[0])
                self.same(b, rows[1])
                self.same(rng, torch.get_rng_state())
                for k, t in net.state_dict().items():
                    self.same(t, state[k])
                self.assertTrue(all(p.grad is None and not p.requires_grad for p in net.parameters()))
                probe = torch.ones_like(one[:, :32], dtype=torch.float32, requires_grad=True)
                (probe * one[:, :32]).sum().backward()
                self.same(probe.grad, expected[0][:, :32].float())

    def test_positions_carry_and_future_isolation(self):
        net, a, b = _fixture()
        other = a.clone()
        other[:, 8192:] = b[:, 8192:]
        with Session(net, capture=False) as session:
            seen = []
            original = session._encode

            def inspect(blocks, past, offset):
                if type(offset) is int:
                    self.assertEqual(offset, 0)
                    self.assertTrue(all(value is None for value in past))
                else:
                    self.assertIs(offset, session._offset)
                    self.assertEqual(offset.dtype, torch.long)
                    self.assertIs(past, session._past)
                    self.assertTrue(all(t.dtype == torch.float32 and t.abs().sum() > 0
                                        for t in past))
                position = int(offset) if type(offset) is int else offset.item()
                seen.append(position)
                observed = net.rotation(blocks, offset)
                expected = net.rotation(blocks, position)
                for x, y in zip(observed, expected, strict=True):
                    self.same(x, y)
                return original(blocks, past, offset)

            with patch.object(session, "_encode", inspect):
                x = _run(session, net, a)
                y = _run(session, net, other)
            self.assertEqual(seen, [0, 4096, 8192] * 2)
            self.same(x[:, :8192], y[:, :8192])
            self.assertFalse(torch.equal(x[:, 8192:], y[:, 8192:]))
            with _bf16():
                self.same(y, architecture.extract_teacher(net, other))

    def test_fake_graph_reuses_one_hidden_buffer_across_cuts_and_rows(self):
        net, a, b = _fixture()
        with Session(net) as session:
            # Route the device branch through one mutable output. This simulates
            # graph output ownership only, with all tensor work on the CPU.
            class Fake:
                calls = 0

                def replay(self):
                    self.calls += 1
                    session._hidden.copy_(session._continuation())

            session._capture_enabled = True
            session._graph = Fake()
            session._hidden = torch.empty((1, 4096, net.cfg.d_model), dtype=torch.bfloat16)
            session._addresses = session._storage()
            x = _run(session, net, a)
            y = _run(session, net, b)
            session._hidden.zero_()
            self.assertEqual(session._graph.calls, 4)
            self.assertEqual(session.counts(), dict(rows=2, first=2, continuations=4, replays=4))
            with _bf16():
                self.same(x, architecture.extract_teacher(net, a))
                self.same(y, architecture.extract_teacher(net, b))

    def test_interruption_invalidates_until_rebuilt(self):
        net, a, b = _fixture()
        with Session(net) as session:
            cached = tuple(session._view.encoder)
            with patch.object(session, "_continuation", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    _run(session, net, a)
            self.assertEqual(session.counts()["rows"], 0)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                _run(session, net, b)
        session.close()
        self.assertTrue(all(layer.qkv is None and layer.down is None for layer in cached))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            _run(session, net, a)
        with Session(net) as rebuilt, _bf16():
            self.same(rebuilt(net, b), architecture.extract_teacher(net, b))

    def test_reject_mutation_and_stale_storage(self):
        net, a, _ = _fixture()
        with Session(net) as session:
            net.encoder[0].down.weight.add_(0)
            with self.assertRaisesRegex(ValueError, "changed"):
                _run(session, net, a)
        with Session(net) as session:
            net.enc_norm.weight = torch.nn.Parameter(net.enc_norm.weight.detach(), requires_grad=False)
            with self.assertRaisesRegex(ValueError, "changed"):
                _run(session, net, a)
        with Session(net) as session:
            session._offset = session._offset.clone()
            with self.assertRaisesRegex(ValueError, "changed"):
                _run(session, net, a)
        for value in (a, net.encoder[0].qkv.weight):
            with Session(net) as session:
                original = session._continuation

                def changed():
                    value.add_(0)
                    return original()

                with patch.object(session, "_continuation", changed):
                    with self.assertRaisesRegex(ValueError, "changed"):
                        _run(session, net, a[:, :8192])

    def test_inputs_and_precision_fail_closed(self):
        net, a, _ = _fixture()
        other, _, _ = _fixture()
        with Session(net) as session, self.assertRaises(ValueError):
            _run(session, other, a)
        for row in (a.float(), a[0], a.expand(2, -1), a[:, :4096], a[:, :8224],
                    a[:, ::2], torch.full_like(a, -1), torch.full_like(a, net.cfg.text_vocab)):
            with Session(net) as session, self.assertRaises(ValueError):
                _run(session, net, row)
        with Session(net) as session, self.assertRaises(ValueError):
            session(net, a)
        for dtype, cached in ((torch.bfloat16, True), (torch.float16, False)):
            with (Session(net) as session, torch.autocast("cpu", dtype=dtype, cache_enabled=cached),
                  self.assertRaises(ValueError)):
                session(net, a)
        with Session(net) as session, torch.inference_mode(), self.assertRaises(ValueError):
            _run(session, net, a)
        with self.assertRaises(ValueError):
            Session(net, capture=True)
        net.train()
        with self.assertRaises(ValueError):
            Session(net)
        net.eval().requires_grad_(True)
        with self.assertRaises(ValueError):
            Session(net)
