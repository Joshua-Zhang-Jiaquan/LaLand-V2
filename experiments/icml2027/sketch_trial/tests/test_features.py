from hashlib import sha256
import unittest

import numpy as np

from sketch_index import VOCAB
from sketch_law import predict
from sketch_trial.addresses import lookup, native_order
from sketch_trial.features import FEATURES, propose, revise
from sketch_trial.projection import encode, feedback, fit_transform, raw, signs


def fixture(length=432, seed=42):
    rng = np.random.default_rng(seed)
    words = rng.integers(48, size=length, dtype=np.uint32)
    words[32:96] = np.resize(np.array([8, 2, 3, 0, 27, 21], np.uint32), 64)
    # Repeat a small number of semantic buckets and several exact prefixes.
    codes = rng.integers(4, size=length, dtype=np.uint64)
    v = rng.normal(size=(256, 48))
    lp = v - np.log(np.sum(np.exp(v), axis=1))[:, None]
    return words, codes, lp


def capture(words, lp):
    _, i = np.unique(words[:-1], return_index=True)
    first = np.sort(i).astype(np.int32)
    labels = words[-256:].astype(np.int32)
    top = np.argsort(-lp, axis=1, kind="stable")[:, :16].astype(np.int32)
    score = np.take_along_axis(lp, top, axis=1)
    rank = np.searchsorted(first, np.arange(len(words)-256, len(words))).astype(np.int32)
    table = lp[:, words[first]].astype(np.float32)
    table[np.arange(len(first))[None, :] >= rank[:, None]] = np.nan
    return dict(words=words[first].astype(np.int32), first=first, nknown=rank,
                fingerprint=sha256(words.astype("<u4").tobytes()).hexdigest(), dictionary=table,
                entropy=-np.sum(np.exp(lp) * lp, axis=1),
                target=lp[np.arange(256), labels], y=labels, high=score[:, 0],
                pred=top[:, 0], top_id=top, top_lp=score)


def frequency():
    return np.linspace(0., 1., VOCAB)


class TestFeatures(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(2049, 640)).astype(np.float32)
        b = (x.view(np.uint32) >> 16).astype(np.uint16)
        whole = raw(b)
        self.assertTrue(np.array_equal(whole[1024:1025], raw(b[1024:1025])))
        self.assertTrue(np.array_equal(raw((b.astype(np.uint32) << 16).view(np.float32)), whole))
        reader = fit_transform([(np.arange(2049), b)], documents=1, length=2049)
        keys, real = reader.apply(b)
        self.assertTrue(np.array_equal(encode(real), keys[-256:]))
        self.assertTrue(np.array_equal(encode(signs(keys)), keys))
        self.assertLessEqual(abs(real).max(), 4.)
        self.assertTrue((reader.frequency[2049:] == 0).all())
        with self.assertRaises(ValueError):
            fit_transform([(np.arange(2049), b)], documents=2, length=2049)

    def test_no_op_feedback(self):
        words, keys, lp = fixture()
        trace = capture(words, lp)
        a = propose(words, keys, trace, frequency(), "F")
        b = propose(words, keys, trace, frequency(), "R", keys[-256:])
        for k in ["ptr", "X", "words", "logp"]:
            self.assertTrue(np.array_equal(getattr(a.batch, k), getattr(b.batch, k)))
        self.assertTrue(np.array_equal(a.representative, b.representative))
        theta = np.linspace(-1., 1., len(FEATURES))
        pa, pb = predict(a.batch, theta), predict(b.batch, theta)
        self.assertTrue(np.array_equal(pa.listed, pb.listed))
        result, flags = a.observe(pa, words, trace)
        self.assertTrue(np.array_equal(result.nll, b.observe(pb, words, trace)[0].nll))
        self.assertFalse(np.any(flags["reserved"] & flags["offered"]))
        with self.assertRaises(ValueError):
            b.observe(pa, words, trace)

    def test_direct_full_law(self):
        words, keys, lp = fixture()
        trace = capture(words, lp)
        theta = np.sin(np.arange(len(FEATURES))) * .55
        for mode in ("L", "S", "F"):
            q = propose(words, keys, trace, frequency(), mode)
            f = predict(q.batch, theta)
            s, flags = q.observe(f, words, trace)
            dense = lp.copy()
            rows = np.repeat(np.arange(256), np.diff(q.batch.ptr))
            dense[rows, q.batch.words] += f.delta
            dense -= np.log(np.exp(dense).sum(1))[:, None]
            np.testing.assert_allclose(s.nll, -dense[np.arange(256), trace["y"]], atol=3e-7, rtol=0)
            np.testing.assert_array_equal(s.pred, dense.argmax(1))
            for i in (0, 3, 92, 209, 255):
                n = len(words) - 256 + i
                self.assertEqual(flags["repeated"][i], words[n] in words[:n])
            if mode == "L":
                for name in ("agreement", "best_agreement", "semantic", "extra"):
                    self.assertFalse(q.batch.X[:, FEATURES.index(name)].any())
            cap = dict(L=32, S=64, F=96)[mode]
            self.assertTrue(np.all((q.unique <= q.postings) & (q.postings <= cap)))
            self.assertTrue(np.all(q.supported <= q.unique))
            self.assertTrue((np.diff(q.batch.ptr) <= 15 + cap).all())

    def test_prefix_invariance(self):
        words, codes, lp = fixture(274)
        k = 99
        point = len(words) - 256 + k
        other = words.copy()
        other[point:] = (other[point:] + 1) % 47
        altered = codes.copy()
        altered[point + 1:] ^= 345
        trace = capture(words, lp)
        alt = capture(other, lp)
        # The feature map works without either label field.
        for t in (trace, alt):
            del t["target"], t["y"]
        theta = np.arange(len(FEATURES)) * .008
        def pair(w, c, t):
            s = propose(w, c, t, frequency(), "S")
            real = signs(c[-256:]) * .11
            second = revise(s, c, real, theta)
            r = propose(w, c, t, frequency(), "R", second)
            return s, r, second
        a, b, q = pair(words, codes, trace)
        c, d, r = pair(other, altered, alt)
        self.assertTrue(np.array_equal(q[:k+1], r[:k+1]))
        for left, right in ((a, c), (b, d)):
            n = left.batch.ptr[k+1]
            np.testing.assert_array_equal(left.batch.ptr[:k+2], right.batch.ptr[:k+2])
            np.testing.assert_array_equal(left.representative[:n], right.representative[:n])
            for name in ("words", "logp", "X"):
                np.testing.assert_array_equal(getattr(left.batch, name)[:n], getattr(right.batch, name)[:n])
            v = predict(left.batch, theta).listed
            w = predict(right.batch, theta).listed
            np.testing.assert_array_equal(v[:n], w[:n])

    def test_representative_and_counts(self):
        words, codes, lp = fixture()
        tr = capture(words, lp)
        p = propose(words, codes, tr, frequency(), "F")
        q = lookup(words, codes, tr, "F")
        for i in (0, 2, 10, 88, 193, 255):
            t = len(words) - 256 + i
            eligible = set(int(v) for v in q.positions[i] if v >= 0 and words[v] != p.reserved[i])
            self.assertEqual(len(eligible), p.unique[i])
            def rank(j):
                m = 0
                while m < min(16, j) and words[j-m-1] == words[t-m-1]:
                    m += 1
                return m, 64 - int(codes[t] ^ codes[j]).bit_count(), j
            for j in range(p.batch.ptr[i], p.batch.ptr[i+1]):
                choices = [v for v in eligible if words[v] == p.batch.words[j]]
                self.assertEqual(p.representative[j], max(choices, key=rank, default=-1))
                count = p.batch.X[j, FEATURES.index("posting_count")]
                self.assertAlmostEqual(float(count), np.log2(1 + len(choices)) / 7.)

    def test_tied_maximum_and_no_evidence(self):
        words, codes, lp = fixture(257)
        trace = capture(words, np.full_like(lp, -np.log(48.)))
        trace["pred"] = np.full(256, 47, dtype=np.int32)
        ids, values = native_order(trace)
        self.assertTrue((ids[:, 0] == 47).all())
        self.assertTrue(np.all(np.diff(np.sort(ids, 1), axis=1) > 0))
        self.assertTrue(np.array_equal(values, trace["top_lp"]))
        original = signs(codes[-256:]) * .12
        ptr = np.arange(257, dtype=np.int32)
        reps = np.full(256, -1, np.int32)
        weights = np.full(256, .75)
        np.testing.assert_array_equal(feedback(original, ptr, reps, codes, weights), codes[-256:])
        with self.assertRaisesRegex(ValueError, "original suffix"):
            feedback(np.roll(original, 1, axis=0), ptr, reps, codes, weights)
        reps[0] = 1
        with self.assertRaises(ValueError):
            feedback(original, ptr, reps, codes, weights)


if __name__ == "__main__":
    unittest.main()
