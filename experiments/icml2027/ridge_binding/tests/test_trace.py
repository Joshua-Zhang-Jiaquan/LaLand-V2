"""Generated dense dictionaries, old binding interventions and causal suffixes."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import prefix_ridge as ridge
from ridge_binding.trace import MODES, _cg, _projected, trace

N, D, S, OLD = 16384, 64, 256, 12288
START = N - S


def fixture(seed=538):
    rng = np.random.default_rng(seed)
    keys = rng.normal(size=(N, D))
    keys[:, :8] *= 1.8
    keys /= np.linalg.norm(keys, axis=1)[:, None]
    keys[2::211] = 0.
    keys[START + 1] = 0.
    ids = rng.integers(0, 61, N, dtype=np.int32)
    ids[[0, 4096, 8192, OLD - 1, OLD, START-1, START, START+1]] = np.arange(100, 108)
    rows = [np.array([], np.int32) if j == 13 else
            np.array([103, 1, 101, 100, 104, 0, 102, 106, 105, 107, 248069], np.int32)
            for j in range(S)]
    ptr = np.cumsum([0, *map(len, rows)], dtype=np.int32)
    return keys, ids, ptr, np.concatenate(rows)


class Binding(unittest.TestCase):
    def test_original_and_cropped_signals(self):
        x, w, p, ids = fixture()
        for a in (x, w, p, ids):
            a.setflags(write=False)
        got, audit = trace(x, w, p, ids, check=255)
        full, full_bytes = ridge.trace(x, w, p, ids)
        crop, crop_bytes = ridge.trace(x, w, p, ids, width=4096, modes=("full",))
        self.assertEqual(tuple(got), ("C1", "C2", "C4", "C8", "E", "P", "L", "R"))
        for name, old in (("C1", "one"), ("C2", "two"), ("E", "full")):
            assert_array_equal(got[name], full[old])
        assert_array_equal(got["P"], crop["full"])
        self.assertEqual((audit["full_bytes"], audit["short_bytes"]), (full_bytes, crop_bytes))
        capacity = np.unique(w[:START]).size + S
        self.assertEqual(audit["rotation_bytes"], 4 * capacity * D * 8)
        self.assertEqual(audit["checked"], 1)
        for k in ("direct_max_error", "compatibility_max_error"):
            self.assertLessEqual(audit[k], 1.e-10)
        for name, fields in got.items():
            self.assertEqual((fields.dtype, fields.shape), (np.float64, (len(ids), 3)))
            assert_array_equal(fields[p[1]:p[2]], 0.)
            assert_array_equal(fields[ids == 248069], 0.)
        for left, right in (("C2", "C4"), ("C4", "C8"), ("C8", "E")):
            self.assertGreater(float(np.abs(got[left] - got[right]).max()), 1.e-8)

    def test_rotation_direction_and_chronology(self):
        x, w, ptr, ids = fixture(182)
        got, _ = trace(x, w, ptr, ids, check=0)
        # Four singleton words in the old interval witness both wraps exactly.
        for target, left, right in ((100, 101, 102), (101, 102, 100), (102, 100, 101)):
            assert_array_equal(got["L"][ids == target], got["E"][ids == left])
            assert_array_equal(got["R"][ids == target], got["E"][ids == right])
            assert_array_equal(got["P"][ids == target], 0.)
        untouched = np.isin(ids, [104, 105, 106, 107])
        for k in ("L", "R"):
            assert_array_equal(got[k][untouched], got["E"][untouched])
        # Check a word that occurs on both sides of the cut and repeats live.
        for j in (0, 2, 31, 32, 255):
            pos = START+j
            v = np.linalg.solve(.25*np.eye(D) + (D/pos)*(x[:pos].T @ x[:pos]), x[pos])
            sl = slice(ptr[j], ptr[j+1])
            for word in (1, 103, 106):
                positions = np.flatnonzero(w[:pos] == word)
                for name, shift in (("E", 0), ("L", 4096), ("R", -4096)):
                    take = positions.copy()
                    past = take < OLD
                    take[past] = (take[past] + shift) % OLD
                    expected = np.zeros(3)
                    if len(take):
                        total = sum(x[i] @ v for i in take)
                        expected[:] = total / np.sqrt(len(take)), total / len(take), x[take[-1]] @ v
                    actual = got[name][sl][ids[sl] == word][0]
                    assert_allclose(actual, expected, atol=1.e-12, rtol=0.)

    def test_no_lookahead(self):
        keys, words, ptr, ids = fixture(311)
        left, _ = trace(keys, words, ptr, ids)
        j = 32
        words[START+j:] = 2
        keys[START+j+1:] *= -1
        right, _ = trace(keys, words, ptr, ids, check=j)
        for mode in MODES:
            assert_array_equal(left[mode][:ptr[j+1]], right[mode][:ptr[j+1]])
            self.assertFalse(np.array_equal(left[mode][ptr[j+1]:], right[mode][ptr[j+1]:]))

    def test_zero_keys_and_empty_candidates(self):
        x = np.zeros((N, D))
        ids = np.zeros(N, np.int32)
        signals, audit = trace(x, ids, np.zeros(S+1, np.int32), np.empty(0, np.int32), check=7)
        self.assertEqual(audit["direct_max_error"], 0.)
        for a in signals.values():
            self.assertEqual(a.shape, (0, 3))
        x[0, 0] = x[START:, 0] = 1.
        ptr = np.arange(S+1, dtype=np.int32)
        signals, _ = trace(x, ids, ptr, ids[-S:], check=0)
        for name in MODES:
            if name == "P":
                assert_array_equal(signals[name][0], 0.)
            else:
                first = 1. / (.25 + D / START)
                assert_allclose(signals[name][0], [first / np.sqrt(START), first / START, 0.],
                                atol=1.e-14, rtol=0.)
        for name in ("C2", "C4", "C8"):
            assert_array_equal(signals[name], signals["C1"])

    def test_c8_conjugacy_on_known_diagonal(self):
        # One highly repeated axis and a nearly clustered remaining spectrum.
        # These integer storage counts give an exact unscaled diagonal Gram.
        counts = np.r_[8190, np.arange(95, 158)]
        x = np.repeat(np.eye(D), counts, axis=0)
        self.assertEqual(len(x), START)
        gram = np.diag(counts.astype(np.float64))
        q = np.full(D, .125)
        target = _projected(x, q)
        actual = _cg(q, gram, START)
        for k in target:
            assert_allclose(actual[k], target[k], atol=1.e-12, rtol=0.)

        # Negative control retaining the naive FP64 recurrence.
        r = p = q
        rr = q @ q
        z = np.zeros_like(q)
        for _ in range(8):
            gp = .25 * p + (D / START) * (gram @ p)
            alpha = rr / (p @ gp)
            z += alpha * p
            r = r - alpha * gp
            previous, rr = rr, r @ r
            p = r + (rr / previous) * p
        self.assertGreater(float(np.max(np.abs(z - target["C8"]))), 1.e-10)

        # Check all three features, including the large repeated-word sum.
        stream = np.vstack((x, np.broadcast_to(q, (S, D))))
        words = np.r_[np.repeat(np.arange(D), counts), np.full(S, 90)].astype(np.int32)
        ids = np.tile(np.arange(D, dtype=np.int32), S)
        got, audit = trace(stream, words, np.arange(S+1, dtype=np.int32)*D, ids, check=0)
        self.assertLessEqual(audit["direct_max_error"], 1.e-10)
        v = target["C8"]
        expected = np.column_stack((v * np.sqrt(counts), v, v))
        assert_allclose(got["C8"][:D], expected, atol=1.e-10, rtol=0.)

    def test_reject_invalid_or_ambiguous_inputs(self):
        x, w, ptr, ids = fixture()
        for invalid in (True, -1, S, 1.5):
            self.assertRaises(ValueError, trace, x, w, ptr, ids, check=invalid)
        self.assertRaises(ValueError, trace, x[:-1], w, ptr, ids)
        self.assertRaises(ValueError, trace, x[:, :-1], w, ptr, ids)
        self.assertRaises(ValueError, trace, x.astype(np.float32), w, ptr, ids)
        self.assertRaises(ValueError, trace, x, w.astype(np.int64), ptr, ids)
        self.assertRaises(ValueError, trace, x, w, ptr[:-1], ids)
        self.assertRaises(ValueError, trace, x, w, ptr.astype(np.int64), ids)
        self.assertRaises(ValueError, trace, x, w, ptr, ids.astype(np.uint32))
        self.assertRaises(ValueError, trace, x, w, ptr, ids[1:])
        broken = ptr.copy()
        broken[4] = 0
        self.assertRaises(ValueError, trace, x, w, broken, ids)
        for bad in (np.nan, np.inf, 9., np.finfo(np.float64).tiny):
            x[0] = 0.
            x[0, 0] = bad
            self.assertRaises(ValueError, trace, x, w, ptr, ids)
        x[0] = 0.
        for bad in (-1, 248070, ids[1]):
            ids[0] = bad
            self.assertRaises(ValueError, trace, x, w, ptr, ids)
        ids[0] = 1000
        w[0] = -1
        self.assertRaises(ValueError, trace, x, w, ptr, ids)
        w[0] = 0
        x[START, 0] = 9.
        self.assertRaises(ValueError, trace, x, w, ptr, ids)
