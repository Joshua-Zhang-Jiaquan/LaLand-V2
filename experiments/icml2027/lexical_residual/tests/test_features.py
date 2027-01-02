"""Generated lexical proposals and a scalar, position-by-position reference."""

import math
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import sketch_lexical
import sketch_local as local
from sketch_trial.features import FEATURES
from sketch_trial.tests.test_features import capture, frequency

from lexical_residual.features import extract

MASK64 = (1 << 64) - 1
BLANK = np.broadcast_to(np.uint64(0), (16384,))


def sample(seed=173):
    rng = np.random.default_rng(seed)
    words = rng.integers(0, 64, 16384, dtype=np.uint32)
    words[-256:-210] = words[15100:15146]
    logits = rng.standard_normal((256, 64))
    lp = logits - np.log(np.exp(logits).sum(axis=1))[:, None]
    prompt = rng.integers(2**64, size=3840, dtype=np.uint64)
    active = rng.integers(2**64, size=256, dtype=np.uint64)
    return words, lp, prompt, active


def flat(words):
    return capture(words, np.full((256, 64), -math.log(64)))


def scalar(words, gl, prompt, active):
    """Read the frozen lexical index online and group each word's occurrences."""
    batch = gl.batch
    z = {k: np.zeros((len(batch.words), 6)) for k in ("aligned", "rotated", "control")}
    counts = np.zeros(len(batch.words), np.int32)
    with sketch_lexical.Index(len(words)) as index:
        index.extend(words[:16128], BLANK[:16128])
        for t in range(256):
            positions = set(map(int, index.lexical().ravel()))
            by_word = {}
            for p in positions:
                if 12288 <= p < 16128 and words[p] != gl.reserved[t]:
                    by_word.setdefault(int(words[p]), []).append(int(prompt[p-12288]))
            for i in range(batch.ptr[t], batch.ptr[t+1]):
                codes = by_word.pop(int(batch.words[i]), [])
                n = len(codes)
                if n == 0:
                    continue
                counts[i] = n
                s, f, r = (float(batch.X[i, FEATURES.index(k)])
                           for k in ("surprise", "suffix", "recency"))
                z["control"][i] = (1., math.log2(n+1)/6, s, f, r, s*f)
                for mode in ("aligned", "rotated"):
                    agree = []
                    for code in codes:
                        if mode == "rotated":
                            code = ((code << 16) & MASK64) | (code >> 48)
                        agree.append(1. - (code ^ int(active[t])).bit_count()/32.)
                    m = max(agree)
                    z[mode][i] = (1., sum(agree)/n, m, m*s, m*f, m*r)
            if by_word:
                raise AssertionError("an eligible word was absent from GL")
            index.append(int(words[16128+t]), 0)
    return z, counts


class Features(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freq = frequency()
        cls.freq.setflags(write=False)

    def test_exact_gl_and_scalar_reference(self):
        w, lp, p, a = sample()
        trace = capture(w, lp)
        blind = {k: trace[k] for k in local.FIELDS}
        for x in (w, p, a):
            x.setflags(write=False)
        original = local.LEXICAL(w, BLANK, blind, self.freq, "L")
        gl, z, counts = extract(w, blind, self.freq, p, a)
        local._same_proposal(gl, original)
        self.assertEqual(gl.capacity_bytes, original.capacity_bytes)
        expected, sizes = scalar(w, original, p, a)
        self.assertGreater(np.count_nonzero(counts > 1), 0)
        self.assertEqual(counts.dtype, np.int32)
        assert_array_equal(counts, sizes)
        self.assertEqual(tuple(z), ("aligned", "rotated", "control"))
        for k, x in z.items():
            self.assertEqual((x.shape, x.dtype), ((len(sizes), 6), np.float64))
            self.assertTrue(x.flags.c_contiguous)
            assert_array_equal(x[sizes == 0], 0.)
            if k == "control":
                # Scalar libm and vector log2 may differ by one ulp.
                assert_allclose(x[:, 1], expected[k][:, 1], rtol=0., atol=2e-16)
                assert_array_equal(x[:, 2:], expected[k][:, 2:])
            else:
                assert_array_equal(x, expected[k])
            assert_array_equal(x[:, 0], sizes > 0)
        self.assertFalse(np.array_equal(z["aligned"], z["rotated"]))

    def test_overlapping_channels_and_all_negative_agreement(self):
        w = np.full(16384, 27, np.uint32)
        p = np.full(3840, MASK64, np.uint64)
        a = np.zeros(256, np.uint64)
        gl, z, counts = extract(w, flat(w), self.freq, p, a)
        # Each of four suffix lengths returned the same eight positions.
        self.assertEqual(gl.postings[0], 32)
        self.assertEqual(gl.unique[0], 8)
        assert_array_equal(np.add.reduceat(counts, gl.batch.ptr[:-1]),
                           np.maximum(8 - np.arange(256), 0))
        for name in ("aligned", "rotated"):
            assert_array_equal(z[name][counts > 0, 1:3], -1.)
            assert_array_equal(z[name][counts == 0], 0.)

    def test_both_prompt_edges_and_exclusion_of_accepted_suffix(self):
        w = np.full(16384, 18, np.uint32)
        w[12286:12289] = [3, 3, 28]
        w[16126:] = 3
        p = np.zeros(3840, np.uint64)
        p[0] = MASK64
        gl, z, counts = extract(w, flat(w), self.freq, p, np.zeros(256, np.uint64))
        for row in (0, 1):
            ids = range(gl.batch.ptr[row], gl.batch.ptr[row+1])
            live = {int(gl.batch.words[i]): i for i in ids if counts[i]}
            # 12287 and 16128 also hold 3 after 3. Neither is eligible.
            self.assertEqual(set(live), {3, 28})
            self.assertEqual(counts[live[3]], 1)
            self.assertEqual(counts[live[28]], 1)
            self.assertEqual(z["aligned"][live[3], 2], 1.)
            self.assertEqual(z["aligned"][live[28], 2], -1.)

    def test_reserved_word_only_is_empty(self):
        w = np.full(16384, 15, np.uint32)
        _, _, p, a = sample()
        gl, z, counts = extract(w, flat(w), self.freq, p, a)
        assert_array_equal(gl.reserved, 15)
        assert_array_equal(counts, 0)
        for x in z.values():
            assert_array_equal(x, 0.)

    def test_outcome_blind_and_prefix_invariant(self):
        w, lp, p, a = sample()
        raw = capture(w, lp)

        class Guard(dict):
            def __getitem__(self, k):
                if k in ("y", "target"):
                    raise AssertionError("label access")
                return super().__getitem__(k)

        gl, z, n = extract(w, Guard(raw), self.freq, p, a)
        alt, u, m = extract(w, raw, self.freq, ~p, a)
        local._same_proposal(gl, alt)
        assert_array_equal(n, m)
        assert_array_equal(z["control"], u["control"])
        self.assertFalse(np.array_equal(z["aligned"], u["aligned"]))
        t = 32
        w[16128+t:] ^= 31
        a[t+1:] ^= np.uint64(MASK64)
        lp[t+1:] = lp[t+1:, ::-1]
        other, v, h = extract(w, capture(w, lp), self.freq, p, a)
        end = gl.batch.ptr[t+1]
        assert_array_equal(gl.batch.ptr[:t+2], other.batch.ptr[:t+2])
        for k in ("words", "X", "logp"):
            assert_array_equal(getattr(gl.batch, k)[:end], getattr(other.batch, k)[:end])
        assert_array_equal(n[:end], h[:end])
        for k in z:
            assert_array_equal(z[k][:end], v[k][:end])

    def test_bad_inputs_and_stale_trace(self):
        w, lp, p, a = sample()
        trace = capture(w, lp)
        args = [w, trace, self.freq, p, a]
        for i in (0, 2, 3, 4):
            x = args[i]
            for bad in (None, x[1:], x.astype(np.int32), x[:, None], np.ma.array(x)):
                altered = args.copy()
                altered[i] = bad
                self.assertRaises(ValueError, extract, *altered)
        for bad in ({}, dict(trace, fingerprint="invalid"), dict(trace, first=np.array([-1])),
                    dict(trace, nknown=trace["nknown"]+1)):
            self.assertRaises(ValueError, extract, w, bad, self.freq, p, a)
        self.assertRaises(ValueError, extract, w, trace, self.freq + 1., p, a)
        self.assertRaises(ValueError, extract, w + 248070, trace, self.freq, p, a)
