"""Generated traces only. Check packed forecasts against a chronological one-row scorer."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from sketch_clock import rows
from sketch_compose import compose
from sketch_index import Index, storage
import sketch_intervention
from sketch_law import predict
import sketch_lexical
from sketch_local import compare
from sketch_trial import addresses, features
from sketch_trial.projection import Transform
from sketch_trial.tests.test_features import capture, frequency
from stream_keys.batch import build, PATHS

N, LONG = 256, 16384
PROMPT = LONG - N


def _equal_row(batch, single, i):
    a, b = batch._batch, single._batch
    s = slice(a.ptr[i], a.ptr[i+1])
    for field in ("words", "logp"):
        assert_array_equal(getattr(a, field)[s], getattr(b, field))
    for field in ("_top", "_high", "_other", "_other_lp"):
        assert_array_equal(getattr(a, field)[i:i+1], getattr(b, field))
    assert_array_equal(batch.pred[i:i+1], single.pred)
    for field in ("delta", "listed", "scale", "adjustment", "residual", "logz"):
        part = s if field in ("delta", "listed") else slice(i, i+1)
        assert_allclose(getattr(batch, field)[part], getattr(single, field), atol=1.e-12, rtol=0.)


class TestBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(404)
        words = rng.integers(32, size=LONG, dtype=np.uint32)
        words[PROMPT:] = rng.integers(48, size=N, dtype=np.uint32)
        words[PROMPT-6:PROMPT] = [2, 3, 31, 14, 2, 3]
        words[PROMPT:PROMPT+6] = [47, 46, 47, 46, 47, 46]
        # The first word is new to the prompt and outside the next native top 16.
        logits = rng.normal(size=(N, 64))
        logits[0, 31], logits[1, 47] = -7., -7.
        cls.lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        bank = rng.normal(size=(12, 640)).astype(np.float32)
        bits = (bank.view(np.uint32) >> 16).astype(np.uint16)[rng.integers(12, size=N)]
        bits[1] = bits[0]
        cls.words, cls.bits = words, bits
        cls.trace = capture(words, cls.lp)
        cls.transform = Transform(np.zeros(64), np.full(64, 25.), frequency())
        cls.weights = {k: rng.normal(scale=.3, size=40) for k in "LSFR"}
        blinded = {k: v for k, v in cls.trace.items() if k not in ("y", "target")}
        cls.panel = build(words, bits, blinded, cls.transform, cls.weights)

    def test_empty_start_and_first_acceptance(self):
        p = self.panel
        self.assertEqual(tuple(p.forecasts), PATHS)
        self.assertEqual(p.work["local_bytes"], storage(N))
        self.assertEqual(p.work["global_bytes"], sketch_lexical.storage(LONG))
        self.assertEqual(p.work["projections"], N)
        self.assertGreater(p.work["changed_codes"], 0)
        self.assertEqual(p.revised[0], p.codes[0])
        self.assertIn(31, p.addresses["GL"].ids[0, 15:])
        for k in ("LL", "LS", "LF", "LR"):
            a = p.addresses[k]
            self.assertTrue((a.positions < np.arange(N)[:, None]).all())
            self.assertTrue((a.last < np.arange(N)[:, None]).all())
            self.assertEqual(p.proposals[k].batch.ptr[1], 15)
            self.assertFalse(a.counts[0].any())
            assert_array_equal(a.positions[0], -1)
            assert_array_equal(a.last[0], -1)
        q = p.proposals["LS"]
        row = slice(q.batch.ptr[1], q.batch.ptr[2])
        j = q.batch.ptr[1] + np.flatnonzero(q.batch.words[row] == 47).item()
        self.assertEqual(q.representative[j], 0)
        for field in ("observed", "recency", "posted", "best_agreement", "semantic"):
            self.assertEqual(q.batch.X[j, features.FEATURES.index(field)], 1.)
        self.assertEqual(q.batch.X[j, features.FEATURES.index("frequency")], np.float32(1./12.))
        self.assertEqual(q.batch.X[j, features.FEATURES.index("suffix")], 0.)

    def test_every_prediction_before_acceptance(self):
        p = self.panel
        resolver = rows.TraceMap(self.trace, self.words[:PROMPT])
        with Index(N) as local, sketch_lexical.Index(LONG) as wide:
            wide.extend(self.words[:PROMPT], np.zeros(PROMPT, np.uint64))
            for i in range(N):
                native = resolver.row(self.trace, i)
                positions = wide.lexical()
                global_read = rows._fetch(wide, positions, 0, native.top[0, :15])
                # The zero-code convention for lexical evidence gives 64 on a
                # hit. Pure L policy ignores agreement, as in rows.forecast.
                global_read.agree.fill(0)
                gl = rows._propose(global_read, native, self.transform.frequency, wide.position,
                                   wide.nbytes, False)
                searches = {"GL": gl}
                laws = {"GL": predict(gl.batch, self.weights["L"])}
                assert_array_equal(positions.ravel(), p.addresses["GL"].positions[i])
                for mode in "LSFR":
                    key, query, _, final = rows.forecast(
                        local, self.bits[i:i+1], native, self.transform, self.weights, mode, lambda _: None)
                    self.assertEqual(key, p.codes[i])
                    searches["L"+mode], laws["L"+mode] = final
                    addr = local.lexical() if mode == "L" else local.first(key)
                    if mode in "FR":
                        self.assertEqual(query, key if mode == "F" else p.revised[i])
                        addr = np.vstack((addr, local.second(query)))
                    assert_array_equal(addr.ravel(), p.addresses["L"+mode].positions[i])
                for name, search in searches.items():
                    packed = p.proposals[name]
                    s = slice(packed.batch.ptr[i], packed.batch.ptr[i+1])
                    assert_array_equal(packed.batch.X[s], search.batch.X)
                    assert_array_equal(packed.representative[s], search.representative)
                for mode in "SFR":
                    laws["G"+mode] = (laws["GL"] if i == 0 else
                                      compose(laws["GL"], laws["LL"], laws["L"+mode])[0])
                for name, law in laws.items():
                    _equal_row(p.forecasts[name], law, i)
                word = self.words[PROMPT+i]
                resolver.accept(self.trace, word, PROMPT+i, i == N-1)
                local.append(word, key)
                wide.append(word, 0)
        self.assertIs(features.lookup, addresses.lookup)
        self.assertEqual(sketch_intervention.SMALL, 4096)

    def test_global_anchor_and_dense_likelihood(self):
        loss, hits, _ = self.panel.observe(self.words, self.trace)
        for key in PATHS:
            f = self.panel.forecasts[key]
            b = f._batch
            dense = self.lp.copy()
            dense[b._row, b.words] += f.delta
            dense -= np.log(np.exp(dense).sum(1, keepdims=True))
            assert_allclose(loss[key], -dense[np.arange(N), self.trace["y"]], atol=5.e-7, rtol=0.)
            assert_array_equal(hits[key], dense.argmax(1) == self.trace["y"])
        for key in ("GS", "GF", "GR"):
            self.assertEqual(loss[key][0], loss["GL"][0])
        # The local semantic laws themselves retain their respective trained heads.
        self.assertNotEqual(loss["LR"][0], loss["LL"][0])

    def test_suffix_states_only_and_prompt_isolation(self):
        states = np.full((4096, 640), np.nan, np.float32)
        states[-N:] = (self.bits.astype(np.uint32) << 16).view(np.float32)
        full = build(self.words, states, self.trace, self.transform, self.weights)
        self.assertEqual(compare(self.panel, full, N-1), 0.)
        assert_array_equal(self.panel.real, full.real)
        del full
        changed = self.words.copy()
        changed[:PROMPT] = (changed[:PROMPT]+7) % 32
        alt = build(changed, states, capture(changed, self.lp), self.transform, self.weights)
        self.assertEqual(compare(self.panel, alt, N-1, local_only=True), 0.)
        with self.assertRaises(ValueError):
            compare(self.panel, alt, N-1)

    def test_future_edits(self):
        for j in (0, 31, 255):
            changed = self.words.copy()
            changed[PROMPT+j:] = (changed[PROMPT+j:]+7) % 64
            states = self.bits.copy()
            states[j+1:] ^= np.uint16(32768)
            lp = self.lp.copy()
            lp[j+1:] = lp[j+1:, ::-1].copy()
            alt = build(changed, states, capture(changed, lp), self.transform, self.weights)
            self.assertLessEqual(compare(self.panel, alt, j), 1.e-12)
            assert_array_equal(self.panel.revised[:j+1], alt.revised[:j+1])
            for key, a in self.panel.addresses.items():
                assert_array_equal(a.positions[:j+1], alt.addresses[key].positions[:j+1])
            del alt

    def test_reject_misalignment(self):
        for w, states, trace in (
            (self.words[:-1], self.bits, self.trace),
            (self.words, self.bits[:-1], self.trace),
            (self.words, self.bits.astype(np.float64), self.trace),
            (self.words, self.bits, dict(self.trace, fingerprint="wrong")),
            (self.words, self.bits, dict(self.trace, nknown=self.trace["nknown"]+1)),
        ):
            with self.assertRaises(ValueError):
                build(w, states, trace, self.transform, self.weights)
        with self.assertRaises(ValueError):
            self.panel.observe(self.words, dict(self.trace, target=self.trace["high"]+1.))


if __name__ == "__main__":
    unittest.main()
