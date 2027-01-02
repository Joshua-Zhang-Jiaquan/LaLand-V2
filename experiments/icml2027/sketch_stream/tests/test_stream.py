"""Synthetic pre-emission states and scores. No corpus or model is loaded."""

from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from sketch_clock.rows import TraceMap
from sketch_clock.tests.generated import trace as capture
from sketch_index import VOCAB
from sketch_shared import Index
from sketch_trial.projection import Transform
from sketch_stream import (CUT, LOCAL_PROMPT, LONG, N, PATHS, PHASES, PROMPT, SHORT,
                           Reader, replay, verify)


def generated():
    rng = np.random.default_rng(81512)
    x = rng.integers(0, 12, LONG, dtype=np.uint32)
    x[:CUT] = rng.integers(0, 81, CUT, dtype=np.uint32)
    x[300:308] = x[PROMPT-8:PROMPT]
    x[308] = x[PROMPT] = 81  # old lexical successor, absent from the entire local prompt
    x[PROMPT+19:PROMPT+31] = np.arange(82, 94)
    x[-1] = 95
    bank = rng.standard_normal((68, 640), dtype=np.float32)
    codes = (bank.view(np.uint32) >> 16).astype(np.uint16)
    bits = codes[rng.integers(0, len(codes), SHORT)]
    scores = rng.standard_normal((N, 96))
    scores[:2] = 0.  # native winner outside the top 16, then tied within them
    lp = scores - np.log(np.exp(scores).sum(1))[:, None]
    transform = Transform(np.zeros(64), np.full(64, 260.), np.linspace(0., 1., VOCAB))
    weights = {k: rng.normal(scale=.12, size=40) for k in "LSFR"}
    # Force actual clipping when an old leading word has no local occurrence.
    weights["L"][0], weights["L"][9], weights["R"][0] = -14., 30., 16.
    return x, bits, capture(x, lp), transform, weights, lp


class TestStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = generated()
        cls.args, cls.lp = fixture[:-1], fixture[-1]
        cls.marks = []
        cls.scored = replay(*cls.args, mark=cls.marks.append)
        cls.audit = verify(cls.scored, *cls.args)

    def test_direct_native_columns(self):
        x, bits, trace, transform, weights = self.args
        prompt = x[:PROMPT]
        resolver = TraceMap(trace, prompt)
        rank = np.arange(VOCAB, dtype=np.int32)
        dense = np.full(VOCAB, -np.inf, np.float32)
        with Reader(transform, weights) as reader:
            reader.prefill(prompt, bits[:LOCAL_PROMPT])
            for i in range(35):
                native = resolver.row(trace, i)
                dense[:96] = self.lp[i]
                full = native._replace(rank=rank, scores=dense)
                slot = bits[LOCAL_PROMPT+i:LOCAL_PROMPT+i+1]
                if i == 0:
                    with self.assertRaises(ValueError):
                        reader.forecast(slot, native, dense=True)
                    with self.assertRaises(ValueError):
                        reader.forecast(slot, full)
                    bad = rank.copy()
                    bad[full.top[0, 0]] = -1
                    with self.assertRaisesRegex(ValueError, "misaligned dense"):
                        reader.forecast(slot, full._replace(rank=bad), dense=True)
                law = reader.forecast(slot, full, dense=True)
                expected = self.scored.steps[i].forecasts["GR"]
                np.testing.assert_array_equal(law._batch.words, expected._batch.words)
                for k in ("pred", "listed", "delta", "residual", "scale", "logz"):
                    np.testing.assert_array_equal(getattr(law, k), getattr(expected, k))
                word = int(x[PROMPT+i])
                reader.accept(word)
                resolver.accept(trace, word, PROMPT+i, False)

    def test_all_positions_and_cost_boundary(self):
        run = self.scored
        self.assertEqual(self.audit["paths"], list(PATHS))
        self.assertEqual(self.audit["searches"], ["GL", "LL", "LS", "LR"])
        self.assertLessEqual(self.audit["max_abs_law"], 1.e-12)
        self.assertLessEqual(self.audit["max_abs_nll"], 1.e-12)
        self.assertEqual(run.work["index_bytes"], 7333976)
        self.assertEqual(run.work["resolver_bytes"], 4 * VOCAB)
        self.assertEqual(run.work["projections"], SHORT)
        self.assertGreater(run.work["changed_codes"], 0)
        self.assertGreater(run.work["clipped_entries"], 0)
        self.assertLessEqual(run.work["max_width"], 143)
        expected = dict.fromkeys(PHASES, N)
        expected.update(init=1, trace_setup=1, prompt_projection=15,
                        global_prefill=1, local_prefill=1, release=1)
        self.assertEqual(Counter(self.marks), expected)
        self.assertEqual(self.marks, list(PHASES[:2]) + ["prompt_projection"] * 15
                         + list(PHASES[3:5]) + list(PHASES[5:-1]) * N + ["release"])

        step = run.steps[0]
        wide = step.searches["GL"].read
        self.assertIn(308, wide.positions)
        self.assertIn(81, step.forecasts["GL"]._batch.words)
        self.assertNotIn(81, step.forecasts["LR"]._batch.words)
        self.assertFalse(wide.agree.any())
        self.assertFalse(step.searches["LL"].read.agree.any())
        for i, row in enumerate(run.steps):
            self.assertTrue(np.all(row.searches["GL"].read.positions < PROMPT + i))
            for name in ("LL", "LS", "LR"):
                self.assertTrue(np.all(row.searches[name].read.positions < LOCAL_PROMPT + i))

    def test_guarded_replay_and_edited_future(self):
        x, bits, _, transform, weights = self.args
        change = 31
        words = x.copy()
        words[PROMPT+change:] = (words[PROMPT+change:] + 17) % 96
        states = bits.copy()
        states[LOCAL_PROMPT+change+1:] ^= np.uint16(32768)
        lp = self.lp.copy()
        lp[change+1:] = lp[change+1:, ::-1].copy()
        trace = capture(words, lp)
        count = Counter()

        class Guarded(np.ndarray):
            def __getitem__(self, key):
                i = count["composition"] - 1
                if self.shape == (LONG,):
                    if key not in (slice(None, PROMPT), PROMPT + i):
                        raise AssertionError("premature word access")
                elif self.shape == (N,):
                    if i < 0 or key != slice(i, i+1):
                        raise AssertionError("premature target access")
                elif self.shape == (SHORT, 640):
                    p = LOCAL_PROMPT + count["native_row"] - 1
                    if key not in (slice(None, LOCAL_PROMPT), slice(p, p+1)):
                        raise AssertionError("premature state access")
                return super().__getitem__(key)

        for field in ("target", "y"):
            trace[field] = trace[field].view(Guarded)
        replay_words, replay_bits = words.copy(), states.copy()
        replay_words[PROMPT:] = np.iinfo(np.uint32).max
        replay_bits[LOCAL_PROMPT:] = 0x7fc1  # BF16 NaN until the current state is released

        def release(phase):
            count[phase] += 1
            if phase == "native_row":
                p = LOCAL_PROMPT + count[phase] - 1
                replay_bits[p] = states[p]
            if phase == "composition":
                t = PROMPT + count[phase] - 1
                replay_words[t] = words[t]

        alt = replay(replay_words.view(Guarded), replay_bits.view(Guarded), trace,
                     transform, weights, mark=release)
        self.assertEqual(count["commit"], N)
        np.testing.assert_array_equal(alt.nll[:change], self.scored.nll[:change])
        for i in range(change + 1):
            a, b = self.scored.steps[i], alt.steps[i]
            self.assertEqual(a.second, b.second)
            for name in PATHS:
                old, new = a.forecasts[name], b.forecasts[name]
                for field in ("words", "X", "logp"):
                    np.testing.assert_array_equal(getattr(old._batch, field), getattr(new._batch, field))
                for field in ("listed", "residual", "pred", "delta", "logz"):
                    np.testing.assert_array_equal(getattr(old, field), getattr(new, field))
        self.assertFalse(np.array_equal(self.scored.steps[change+1].searches["LR"].read.positions,
                                        alt.steps[change+1].searches["LR"].read.positions))

    def test_lean_replay_matches_audited_reader(self):
        x, bits, trace, transform, weights = self.args
        fp = (bits.astype(np.uint32) << 16).view(np.float32)
        writes = []

        class Counted(Index):
            def append(self, word, code):
                writes.append((self.position, int(word), int(code)))
                super().append(word, code)

        with patch("sketch_stream.Index", wraps=Counted) as create:
            lean = replay(x, fp, trace, transform, weights, retain=False)
        create.assert_called_once_with(LONG, SHORT)
        self.assertEqual(writes, [(PROMPT+i, int(x[PROMPT+i]), int(step.key))
                                  for i, step in enumerate(self.scored.steps)])
        self.assertEqual(lean.steps, ())
        self.assertEqual(lean.work, self.scored.work)
        for name in ("nll", "hit", "pred", "clipped"):
            np.testing.assert_array_equal(getattr(lean, name), getattr(self.scored, name))
        with self.assertRaisesRegex(ValueError, "retained"):
            verify(lean, *self.args)

    def test_incremental_writer_and_observation(self):
        x, bits, trace, transform, weights = self.args
        prompt = x[:PROMPT]
        resolver = TraceMap(trace, prompt)
        native = resolver.row(trace, 0)
        state = bits[LOCAL_PROMPT:LOCAL_PROMPT+1]
        with Reader(transform, weights) as reader:
            with self.assertRaises(ValueError):
                reader.forecast(state, native)
            with self.assertRaises(ValueError):
                reader.prefill(prompt, bits)
            reader.prefill(prompt, bits[:LOCAL_PROMPT])
            with self.assertRaises(ValueError):
                reader.prefill(prompt, bits[:LOCAL_PROMPT])
            with self.assertRaises(ValueError):
                reader.accept(0)
            with self.assertRaises(ValueError):
                reader.forecast(bits[LOCAL_PROMPT:], native)
            law = reader.forecast(state, native)
            self.assertIs(law, reader.pending.forecasts["GR"])
            self.assertEqual(reader.position, PROMPT)
            score = law.observe(trace["y"][:1], trace["target"][:1])
            self.assertEqual(score.nll[0], self.scored.nll[0])
            with self.assertRaises(ValueError):
                reader.forecast(state, native)
            with self.assertRaises(ValueError):
                reader.accept(VOCAB)
            self.assertIs(law, reader.pending.forecasts["GR"])
            reader.accept(x[PROMPT])
            self.assertEqual(reader.position, PROMPT + 1)
            self.assertIsNone(reader.pending)
            with self.assertRaises(ValueError):
                reader.accept(0)
        self.assertEqual(reader.nbytes, 0)
        with self.assertRaises(RuntimeError):
            reader.forecast(state, native)

    def test_reject_wrong_inputs(self):
        x, bits, trace, transform, weights = self.args
        for words, h in ((x[:-1], bits), (x, bits[:-1]), (x.astype(np.int32), bits),
                         (x, np.ma.array(bits)), (x, bits.astype(np.float64))):
            with self.assertRaises(ValueError):
                replay(words, h, trace, transform, weights)
        with self.assertRaises(ValueError):
            Reader(transform, dict(weights, L=weights["L"][:-1]))
        bad = dict(trace, y=trace["y"] + 1)
        with self.assertRaisesRegex(ValueError, "accepted word"):
            replay(x, bits, bad, transform, weights)
        with self.assertRaisesRegex(ValueError, "retained"):
            verify(replace(self.scored, steps=self.scored.steps[1:]), *self.args)


if __name__ == "__main__":
    unittest.main()
