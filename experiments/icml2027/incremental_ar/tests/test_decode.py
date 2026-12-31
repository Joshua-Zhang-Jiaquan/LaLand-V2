import unittest
from unittest import mock

import torch

from architecture import lexical
from controls.meter import instrument
from cycle_four import model
from evaluation import inference
from incremental_ar import Incremental, decode


def reader(arm="F2"):
    torch.manual_seed(410)
    return model.make(arm, "tiny").eval()


def full_scores(m, state, y, options):
    # Teacher-forcing the *emitted* IDs in a single shifted decoder call is
    # independent of a per-layer cache. The last 32-slot vocabulary call stays
    # small here because these tests use the 96-ID fixture.
    y = y[:, None]
    rotation = m.rotation(y, 0 if state is None else state.keys.size(1) * 16)
    plan, bank, pages, _, _ = m.prepare(
        y,
        rotation,
        False,
        False,
        state,
        diagnostics=dict(options),
        seeds=42,
        read_only=True,
    )
    h, _, frac = m.denoise(y, None, rotation, plan, bank)
    scores = torch.stack(
        [m.score_slots(h, bank, (slice(None), 0, i)) for i in range(32)], 1
    )
    return scores, pages[:, 0], frac


def native_close(a, b):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


class TestDecode(unittest.TestCase):
    @torch.inference_mode()
    def check_scores(
        self, arm, batch, prefix, width, *, bf16=False, options=None, learned=False
    ):
        m = reader(arm)
        if learned:
            # Exercise learned, distinct per-slot shifts and copy reliability.
            # All of these start at constants in the tiny default fixture.
            c = m.copy_head
            for layer in (c.shift, c.reliability, c.gate):
                layer.weight.normal_(std=0.08)
                layer.bias.normal_(std=0.16)
            for t in (c.relative, c.gate_slot, c.slot):
                t.normal_(std=0.18)
        history = torch.randint(m.cfg.text_vocab, (batch, width))
        if width:
            # Include multiple address duplicates, plus token ID 0 which also
            # occurs in invalid padding on a one-block history.
            history[:, ::4] = 0
        given = torch.randint(m.cfg.text_vocab, (batch, prefix))
        options = options or {}
        taps = []

        def observe(i, scores):
            self.assertEqual(i, prefix + len(taps))
            taps.append(scores)

        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            state = m.commit(history) if width else None
            before = (
                (state.keys.size(1), state.index.clone()) if state is not None else None
            )
            a = m.predict(
                state, prefix=given, return_state=True, diagnostics=dict(options)
            )
            b = decode(
                m,
                state,
                prefix=given,
                return_state=True,
                diagnostics=dict(options),
                observer=observe,
            )
            self.assertEqual(len(taps), 32 - prefix)
            self.assertTrue(torch.equal(a[1], b[1]))
            self.assertTrue(torch.equal(given, b[1][:, :prefix]))
            self.assertTrue(torch.equal(a[2], b[2]))
            self.assertTrue(torch.equal(a[4].last, b[4].last))
            self.assertTrue(torch.equal(a[4].index, b[4].index))
            self.assertTrue(torch.equal(a[4].full, b[4].full))
            scores, pages, mass = full_scores(m, state, b[1], options)
            self.assertTrue(torch.equal(pages, b[2]))
            native_close(mass, b[3])
            native_close(a[0], b[0])
            native_close(scores[:, prefix:], torch.stack(taps, 1))
            self.assertEqual(b[4].keys.size(1), width // 16 + 2)
            if before is not None:
                self.assertEqual(before[0], state.keys.size(1))
                self.assertTrue(torch.equal(before[1], state.index))
            native_close(
                m.predict(a[4], generate=False)[0], m.predict(b[4], generate=False)[0]
            )

    def test_empty_and_one_block(self):
        self.check_scores("F1", 1, 0, 0)
        self.check_scores("H1", 2, 1, 32)

    def test_midblock(self):
        for arm, k in (("F2", 15), ("H2", 16), ("F1", 17), ("H1", 31)):
            self.check_scores(arm, 2, k, 160)

    def test_learned_copy_and_shift(self):
        self.check_scores("F2", 2, 0, 256, learned=True)
        self.check_scores("H2", 2, 3, 320, learned=True)
        self.check_scores(
            "H1", 2, 17, 128, learned=True, options=dict(no_alignment=True)
        )

    @torch.inference_mode()
    def test_clamped_starts_at_matching_slot(self):
        m = reader()
        state = m.commit(torch.arange(96)[None])
        expected = m.predict(state, return_state=True)
        for i in (1, 15, 16, 17, 31):
            given = expected[1][0, :i].clone()
            out = decode(m, state, prefix=given, return_state=True)
            self.assertTrue(torch.equal(given, expected[1][0, :i]))
            self.assertTrue(torch.equal(out[1], expected[1]))
            self.assertTrue(torch.equal(out[4].last, expected[4].last))
            native_close(out[3], expected[3])

    def test_autocast(self):
        self.check_scores("F2", 1, 0, 96, bf16=True)
        self.check_scores("H2", 8, 11, 96, bf16=True)

    def test_ablation_and_forcing(self):
        for options in (
            dict(no_copy=True),
            dict(no_alignment=True),
            dict(no_feedback=True),
            dict(no_memory=True),
            dict(force=torch.tensor([[[1, 3]]])),
        ):
            self.check_scores("F2", 1, 21, 128, options=options)

    @torch.inference_mode()
    def test_meter(self):
        m = reader()
        ids = torch.randint(m.cfg.text_vocab, (2, 99))
        a = inference.prefill(m, ids)
        copy = Incremental(m)
        stats = {}
        shell = instrument(copy, stats)
        b = inference.prefill(shell, ids)
        self.assertTrue(
            torch.equal(
                m.predict(a.state, generate=False)[0],
                copy.predict(b.state, generate=False)[0],
            )
        )
        original = m.predict(a.state, prefix=a.prefix, return_state=True)
        with mock.patch.object(lexical, "lookup", wraps=lexical.lookup) as calls:
            result = inference.read(shell, b, generate=True)
        self.assertEqual(
            [c.kwargs["skip"] for c in calls.call_args_list], [False, True]
        )
        self.assertTrue(torch.equal(original[1], result[1]))
        self.assertEqual(stats["committed_tokens"], 2 * 128)
        self.assertEqual(stats["inserted_pages"], 2 * 8)
        self.assertEqual(stats["index_queries"], 2)
        self.assertEqual(stats["body_positions_per_layer"], 64)
        self.assertEqual(stats["vocab_positions"], 2 * 29)
        self.assertEqual(
            stats["block_kv_peak_bytes"], 2 * 2 * 2 * 79 * m.cfg.dh * 4 * len(m.body)
        )
        self.assertTrue(torch.equal(original[4].index, result[4].index))

    @torch.inference_mode()
    def test_partial_no_commit(self):
        m = reader()
        state = m.commit(torch.randint(96, (1, 64)))
        with mock.patch.object(lexical, "lookup", wraps=lexical.lookup) as calls:
            a = decode(m, state, stop=3)
        self.assertEqual([c.kwargs["skip"] for c in calls.call_args_list], [False])
        self.assertTrue(torch.equal(a[1], m.predict(state)[1][:, :3]))
        self.assertEqual(len(a), 4)

    @torch.inference_mode()
    def test_two_blocks_and_immutable_state(self):
        m = reader("H2")
        start = torch.randint(96, (1, 95))
        a = inference.prefill(m, start)
        b = inference.prefill(Incremental(m), start)
        self.assertEqual(
            inference.generate(m, a, 57), inference.generate(Incremental(m), b, 57)
        )
        self.assertTrue(torch.equal(a.state.last, b.state.last))

    @torch.inference_mode()
    def test_fallback_sampling_same_seeds(self):
        m = reader()
        s = m.commit(torch.randint(96, (1, 128)))
        kw = dict(greedy=False, seed=875, prefix=torch.arange(26))
        a = m.predict(s, **kw)
        b = Incremental(m).predict(s, **kw)
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_errors(self):
        m = reader()
        for kw in (
            dict(stop=0),
            dict(stop=18, return_state=True),
            dict(stop=True),
            dict(prefix=torch.zeros(32, dtype=torch.long)),
            dict(prefix=torch.tensor([110])),
            dict(prefix=torch.tensor([0.0])),
            dict(prefix=torch.ones(0, 5, dtype=torch.long)),
        ):
            with self.assertRaises(ValueError):
                decode(m, None, **kw)
        m.train()
        with self.assertRaises(ValueError):
            decode(m, None)
        with self.assertRaises(ValueError):
            Incremental(m)
