"""Single-thread generated streams with no fitted data, model, or scoring corpus."""

from unittest import TestCase

import numpy as np

from sketch_clock import rows
from sketch_clock.tests.generated import trace
from sketch_compose import compose
from sketch_index import VOCAB
from sketch_shared import storage
import sketch_stream as original
from sketch_trial.projection import Transform
from stream_keys.online import LONG, N, PATHS, PHASES, PROMPT, Reader


def generated():
    rng = np.random.default_rng(791)
    words = rng.integers(0, 23, LONG, dtype=np.uint32)
    pattern = np.array([31, 32, 33, 34, 35, 36, 37, 81], np.uint32)
    words[100:108] = words[PROMPT - 8:PROMPT] = pattern
    words[108] = 82  # lexical successor available at the very first forecast
    words[PROMPT:PROMPT + 6] = 81  # deliberately matches the last prompt ID
    words[PROMPT + 13:PROMPT + 38] = 22
    words[PROMPT + 60:PROMPT + 68] = np.arange(83, 91)
    words[-1] = 95
    state = rng.standard_normal((N, 640), dtype=np.float32)
    state[1] = state[0]
    state[2] = state[3] = -state[0]
    state[13:38] = state[12]
    bits = (state.view(np.uint32) >> 16).astype(np.uint16)
    logits = rng.normal(size=(N, 96))
    logits[:2] = 0.
    lp = logits - np.log(np.exp(logits).sum(axis=1))[:, None]
    transform = Transform(np.zeros(64), np.full(64, 500.), np.linspace(0., 1., VOCAB))
    weights = {key: rng.normal(0., .18, 40) for key in "LSFR"}
    weights["S"][13] = 5.
    weights["L"][0], weights["L"][9], weights["R"][0] = -14., 30., 16.
    return words, bits, trace(words, lp), transform, weights, lp


class Online(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words, cls.bits, cls.trace, cls.transform, cls.weights, cls.lp = generated()
        cls.prompt = cls.words[:PROMPT]
        cls.keys = cls.transform.apply(cls.bits)[0]

    def exact(self, a, b):
        self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
        self.assertEqual(a.tobytes(), b.tobytes())

    def same_law(self, a, b):
        for field in ("pred", "listed", "residual", "logz", "scale", "adjustment", "delta"):
            self.exact(getattr(a, field), getattr(b, field))
        for field in ("words", "ptr", "logp", "X", "_top", "_high", "_other",
                      "_other_lp", "_rest", "_scale", "_adjustment"):
            self.exact(getattr(a._batch, field), getattr(b._batch, field))

    def same_step(self, left, right):
        self.assertEqual((left.key, left.second, left.composition),
                         (right.key, right.second, right.composition))
        self.assertEqual(tuple(left.laws), tuple(right.laws))
        self.assertEqual(tuple(left.searches), tuple(right.searches))
        for name in left.laws:
            self.same_law(left.laws[name], right.laws[name])
        for name, a in left.searches.items():
            b = right.searches[name]
            for x, y in zip(a.read, b.read, strict=True):
                self.exact(x, y)
            for field in ("representative", "reserved", "postings", "unique", "supported"):
                self.exact(getattr(a.proposal, field), getattr(b.proposal, field))
            for step, search in ((left, a), (right, b)):
                self.assertEqual(search.proposal.capacity_bytes, storage(LONG, N))
                self.assertIs(search.law, step.laws[name])
                self.assertIs(search.law._batch, search.proposal.batch)

    def test_first_is_only_global(self):
        resolver = rows.TraceMap(self.trace, self.prompt)
        native = resolver.row(self.trace, 0)
        for fast in (False, True):
            marks = []
            with Reader(self.transform, self.weights, fast=fast, mark=marks.append) as reader:
                self.assertEqual(reader.position, 0)
                self.assertEqual(reader.nbytes, 7295576)
                reader.prefill(self.prompt)
                self.assertEqual(reader.position, PROMPT)
                self.assertEqual(reader._crop.position, 0)
                self.assertTrue((reader._crop.first(self.keys[0]) == -1).all())
                state = self.bits[:1].copy()
                active = reader.forecast(state, native)
                step = reader.pending
                self.assertEqual(step.key, self.keys[0])
                self.assertIsNone(step.second)
                self.assertIsNone(step.composition)
                self.assertEqual(tuple(step.laws), ("GL",))
                self.assertEqual(tuple(step.searches), ("GL",))
                self.assertIs(step.forecasts, step.laws)
                self.assertIs(active, step.laws["GL"])
                self.assertIn(108, step.searches["GL"].read.positions)
                self.assertIn(82, active._batch.words)
                self.assertEqual(reader.position, PROMPT)
                self.assertEqual(reader._crop.position, 0)
                state.fill(0)  # accepting must use the original pre-emission key
                reader.accept(self.words[PROMPT])
                self.assertIsNone(reader.pending)
                word, key, _, agreement = reader._crop.evidence(np.array([0], np.int32),
                                                                 self.keys[0])
                self.assertEqual((word[0], key[0], agreement[0]), (81, self.keys[0], 64))
                self.assertEqual(marks, ["init", "global_prefill", "query_projection",
                                         "global_retrieval", "global_lexical", "commit"])
            self.assertEqual(reader.nbytes, 0)

    def check_coordinates(self, step, i):
        for name, search in step.searches.items():
            global_view = name == "GL"
            prefix = self.words[:PROMPT+i] if global_view else self.words[PROMPT:PROMPT+i]
            read = search.read
            valid = read.positions >= 0
            pos = read.positions[valid]
            self.assertTrue(np.all(pos < len(prefix)))
            self.exact(read.ids[15:][valid], prefix[pos])
            if not global_view:
                self.exact(read.prior[valid], self.keys[pos])
            if i in (1, 2, 3, 32, 75, 255):
                for token, count, last in zip(read.ids, read.count, read.last, strict=True):
                    where = np.flatnonzero(prefix == token)
                    self.assertEqual((count, last), (len(where), where[-1] if len(where) else -1))
                b = search.proposal.batch
                for token, recency in zip(b.words, b.X[:, 11], strict=True):
                    where = np.flatnonzero(prefix == token)
                    age = len(prefix) - where[-1] if len(where) else None
                    expected = 0. if age is None else 1. - np.log2(age) / 19.
                    self.assertEqual(recency, np.float32(expected))

    def test_complete_ordinary_and_fast_runs(self):
        resolver = rows.TraceMap(self.trace, self.prompt)
        marks, fast_marks = [], []
        changed, clipped = 0, 0
        with (Reader(self.transform, self.weights, mark=marks.append) as plain,
              Reader(self.transform, self.weights, fast=True, mark=fast_marks.append) as fast,
              original.Reader(self.transform, self.weights) as reference):
            plain.prefill(self.prompt)
            fast.prefill(self.prompt)
            # A different local cut and arbitrary neural prompt in the frozen
            # reference must leave its global lexical forecast unchanged.
            zeros = np.broadcast_to(np.zeros((1, 640), np.uint16), (original.LOCAL_PROMPT, 640))
            reference.prefill(self.prompt, zeros)
            self.assertEqual(reference.nbytes - plain.nbytes, 10 * original.LOCAL_PROMPT)
            for i in range(N):
                t = PROMPT + i
                state, native = self.bits[i:i+1], resolver.row(self.trace, i)
                a = plain.forecast(state, native)
                b = fast.forecast(state, native)
                reference.forecast(state, native)
                step = plain.pending
                self.same_step(step, fast.pending)
                self.same_law(step.laws["GL"], reference.pending.forecasts["GL"])
                self.assertEqual((plain.position, fast.position, plain._crop.position), (t, t, i))
                self.assertEqual(step.key, self.keys[i])
                self.assertEqual(tuple(step.laws), PATHS if i else ("GL",))
                self.assertIs(a, step.laws["GR" if i else "GL"])
                self.assertIs(b, fast.pending.laws["GR" if i else "GL"])
                self.check_coordinates(step, i)
                if i:
                    self.assertEqual(tuple(step.searches), PATHS[:-1])
                    changed += int(step.second != step.key)
                    clipped += step.composition["clipped_entries"]
                    if i in (1, 3, 32, 255):
                        law, info = compose(*(step.laws[k] for k in ("GL", "LL", "LR")))
                        self.same_law(a, law)
                        self.assertEqual(info, step.composition)
                if i == 1:
                    # The suffix crossing the cut belongs only to the global index.
                    self.assertIn(PROMPT, step.searches["GL"].read.positions)
                    self.assertFalse((step.searches["LL"].read.positions >= 0).any())
                    self.assertIn(0, step.searches["LS"].read.positions[32:])
                y, lp = self.trace["y"][i:i+1], self.trace["target"][i:i+1]
                x, z = a.observe(y, lp), b.observe(y, lp)
                for field in ("nll", "hit", "pred", "clipped"):
                    self.exact(getattr(x, field), getattr(z, field))
                for reader in (plain, fast, reference):
                    reader.accept(int(y[0]))
                resolver.accept(self.trace, int(y[0]), t, i == N - 1)
            self.assertGreater(changed, 0)
            self.assertGreater(clipped, 0)
            for reader in (plain, fast):
                self.assertEqual((reader.position, reader._crop.position), (LONG, N))
                # The revised second-query code must never be written.
                tokens, codes, _, _ = reader._crop.evidence(np.arange(N - 96, N, dtype=np.int32), 0)
                self.exact(tokens, self.words[-96:])
                self.exact(codes, self.keys[-96:])
                with self.assertRaises(ValueError):
                    reader.forecast(state, native)
                with self.assertRaises(ValueError):
                    reader.accept(1)
                self.assertEqual(reader.position, LONG)
        self.assertEqual(marks, fast_marks)
        self.assertTrue(set(marks) <= set(PHASES))
        self.assertEqual(marks.count("query_projection"), N)
        self.assertEqual(marks.count("commit"), N)
        self.assertEqual(marks.count("composition"), N - 1)
        self.assertNotIn("prompt_projection", marks)
        self.assertNotIn("local_prefill", marks)

    def test_dense_rows_and_distinct_acceptance_after_position_32(self):
        resolver = rows.TraceMap(self.trace, self.prompt)
        rank = np.arange(VOCAB, dtype=np.int32)
        scores = np.full(VOCAB, -100., np.float32)
        with (Reader(self.transform, self.weights) as compact,
              Reader(self.transform, self.weights, fast=True) as dense):
            compact.prefill(self.prompt)
            dense.prefill(self.prompt)
            for i in range(70):
                row = resolver.row(self.trace, i)
                scores[:96] = self.lp[i]
                native = row._replace(rank=rank, scores=scores)
                bits = self.bits[i:i+1]
                state = (bits.astype(np.uint32) << 16).view(np.float32)
                compact.forecast(bits, row)
                dense.forecast(state, native, dense=True)
                self.same_step(compact.pending, dense.pending)
                token = int(self.words[PROMPT + i])
                if i == 69:
                    # Identical predictions can precede distinct next words.
                    self.assertNotEqual(token, 95)
                    compact.accept(token)
                    dense.accept(95)
                    ids = np.array([95], np.uint32)
                    self.assertEqual(compact._crop.stats(ids)[1][0], -1)
                    self.assertEqual(dense._crop.stats(ids)[1][0], i)
                    self.assertEqual(dense._wide.stats(ids)[1][0], PROMPT + i)
                else:
                    compact.accept(token)
                    dense.accept(token)
                    resolver.accept(self.trace, token, PROMPT + i, False)

    def test_rejections_do_not_advance(self):
        state = self.bits[:1]
        resolver = rows.TraceMap(self.trace, self.prompt)
        first = resolver.row(self.trace, 0)
        invalid = self.prompt.copy()
        invalid[-1] = VOCAB
        for fast in (False, True):
            reader = Reader(self.transform, self.weights, fast=fast)
            with reader:
                with self.assertRaises(ValueError):
                    reader.forecast(state, first)
                with self.assertRaises(ValueError):
                    reader.accept(1)
                for prompt in (self.prompt[:-1], self.prompt.astype(np.int32),
                               np.ma.array(self.prompt, mask=False), invalid):
                    with self.assertRaises(ValueError):
                        reader.prefill(prompt)
                    self.assertEqual(reader.position, 0)
                with self.assertRaises(TypeError):
                    reader.prefill(self.prompt, state)
                reader.prefill(self.prompt)
                with self.assertRaises(ValueError):
                    reader.prefill(self.prompt)
                for i in range(2):
                    row = resolver.row(self.trace, i)
                    t = PROMPT + i
                    with self.assertRaises(ValueError):
                        reader.accept(0)
                    for bad in (state[0], state[:, :-1], state.astype(np.float64),
                                np.full((1, 640), np.nan, np.float32)):
                        with self.assertRaises(ValueError):
                            reader.forecast(bad, row)
                    for bad in (None, row._replace(top=row.top[0]),
                                row._replace(scores=np.zeros(0, np.float32))):
                        with self.assertRaises(ValueError):
                            reader.forecast(state, bad)
                    with self.assertRaises(ValueError):
                        reader.forecast(state, row, dense=1)
                    with self.assertRaises(ValueError):
                        reader.forecast(state, row, dense=True)
                    bogus = row._replace(rank=np.full(VOCAB, -1, np.int32),
                                         scores=np.full(VOCAB, -100., np.float32))
                    with self.assertRaises(ValueError):
                        reader.forecast(state, bogus, dense=True)
                    self.assertIsNone(reader.pending)
                    self.assertEqual(reader.position, t)
                    reader.forecast(state, row)
                    saved = reader.pending
                    with self.assertRaises(ValueError):
                        reader.forecast(state, row)
                    for bad in (-1, VOCAB, True, 1.5):
                        with self.assertRaises((ValueError, TypeError)):
                            reader.accept(bad)
                        self.assertIs(saved, reader.pending)
                        self.assertEqual(reader.position, t)
                    reader.accept(self.words[t])
                    resolver.accept(self.trace, int(self.words[t]), t, False)
                reader.forecast(self.bits[2:3], resolver.row(self.trace, 2))
                self.assertIsNotNone(reader.pending)
            reader.close()
            self.assertIsNone(reader.pending)
            self.assertEqual(reader.nbytes, 0)
            with self.assertRaises(RuntimeError):
                reader.forecast(state, first)
        for kwargs in ({"fast": 1}, {"mark": 1}):
            with self.assertRaises(ValueError):
                Reader(self.transform, self.weights, **kwargs)
        with self.assertRaises(ValueError):
            Reader(self.transform, {"L": self.weights["L"]})
