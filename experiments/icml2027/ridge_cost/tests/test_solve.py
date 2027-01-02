"""Generated, single-mode traces compared with the registered joint experiment."""

from types import FunctionType, SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from prefix_ridge import Memory
from ridge_binding.trace import trace as joint
from ridge_cost import solve

N, D, S = 16384, 64, 256
START = N - S
MODES = ("C2", "C4", "E")


def generated():
    rng = np.random.default_rng(93118)
    x = rng.standard_normal((N, D))
    x[:, :4] *= 2.
    x /= np.linalg.norm(x, axis=1)[:, None]
    x[7:65] = x[0]
    x[4:7] = 0.
    x[START+1] = 0.
    words = rng.integers(0, 120, N, dtype=np.int32)
    words[START+31] = 170
    widths = rng.integers(1, 79, S)
    widths[0], widths[31] = 78, 0
    ptr, rows = [0], []
    for k in widths:
        if k:
            rows.extend(rng.choice(120, size=k, replace=False))
            rows.append(170)
        ptr.append(len(rows))
    return x, words, np.asarray(ptr, np.int32), np.asarray(rows, np.int32)


def counted(mode, args):
    """Private bindings count actual work without changing either implementation."""
    seen = SimpleNamespace(prefills=[], writes=[], products=[], solves=0)

    class Gram:
        def __init__(self, array):
            self.array = array

        def __matmul__(self, direction):
            seen.products[-1] += 1
            return self.array @ direction

        def __rmul__(self, scale):
            return scale * self.array

        def __iadd__(self, change):
            self.array += change
            return self

    class Observed(Memory):
        @classmethod
        def prefill(cls, keys, words, extra):
            seen.prefills.append((len(keys), len(words), extra))
            result = super().prefill(keys, words, extra)
            result._gram = Gram(result._gram)
            return result

        def append(self, key, word):
            seen.writes.append((self.n, int(word)))
            return super().append(key, word)

    def exact(matrix, q):
        seen.solves += 1
        return np.linalg.solve(matrix, q)

    class Numeric:
        linalg = SimpleNamespace(solve=exact)

        def __getattr__(self, name):
            return getattr(np, name)

    direction = FunctionType(solve._direction.__code__, {**vars(solve), "np": Numeric()})

    def read(q, gram, n, steps):
        assert n == START + len(seen.products)
        seen.products.append(0)
        return direction(q, gram, n, steps)

    hooks = {**vars(solve), "Memory": Observed, "_direction": read}
    run = FunctionType(solve.trace.__code__, hooks)
    return run(*args, mode), seen


class Solver(unittest.TestCase):
    def same(self, actual, expected):
        self.assertIs(type(actual), np.ndarray)
        self.assertEqual((actual.dtype, actual.shape), (np.float64, expected.shape))
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue(actual.tobytes() == expected.tobytes(), "different FP64 signal bytes")

    def test_frozen_ragged_stream_and_no_other_solver(self):
        args = generated()
        for a in args:
            a.setflags(write=False)
        x, words, ptr, ids = args
        reference, _ = joint(*args, check=32)
        for mode in MODES:
            self.same(solve.trace(*args, mode), reference[mode])
            actual, seen = counted(mode, args)
            self.same(actual, reference[mode])
            self.assertEqual(seen.prefills, [(START, START, S)])
            self.assertEqual(seen.writes, list(zip(range(START, N), words[START:], strict=True)))
            self.assertEqual(seen.solves, S if mode == "E" else 0)
            iterations = {"C2": 2, "C4": 4, "E": 0}[mode]
            self.assertEqual(seen.products, [iterations if q.any() else 0 for q in x[START:]])
            assert_array_equal(actual[ptr[1]:ptr[2]], 0.)
            # Slot 31 has no candidates. Its acceptance still feeds slot 32.
            self.assertEqual(ids[ptr[33]-1], 170)
            self.assertTrue(actual[ptr[33]-1].any())

    def test_stabilized_c4_on_dominant_axis(self):
        counts = np.r_[8190, np.arange(95, 158)]
        x = np.empty((N, D))
        x[:START] = np.repeat(np.eye(D), counts, axis=0)
        x[START:] = .125
        words = np.r_[np.repeat(np.arange(D), counts), np.full(S, 90)].astype(np.int32)
        ptr = np.arange(S+1, dtype=np.int32) * D
        ids = np.tile(np.arange(D, dtype=np.int32), S)
        args = x, words, ptr, ids
        reference, audit = joint(*args, check=0)
        self.assertLessEqual(audit["direct_max_error"], 1.e-10)
        for mode in MODES:
            self.same(solve.trace(*args, mode), reference[mode])
        self.assertGreater(float(np.abs(reference["C2"] - reference["C4"]).max()), 1.e-5)
        self.assertGreater(float(np.abs(reference["C4"] - reference["E"]).max()), 1.e-5)

    def test_rank_one_prompt_and_strided_input(self):
        # Before the first write the ridge matrix has eigenvalues 64.25
        # and 0.25, the largest attainable condition number for unit keys.
        x = np.zeros((D, N)).T
        x[:START, 0] = 1.
        x[START:] = .125
        x[START+1::3, 1::2] *= -1
        words = np.arange(2*N, dtype=np.int32)[::2] % 5
        ptr = np.arange(S+1, dtype=np.int32)*5
        ids = np.tile(np.arange(5, dtype=np.int32), S)[::-1]
        args = x, words, ptr, ids
        ref, _ = joint(*args, check=0)
        for mode in MODES:
            self.same(solve.trace(*args, mode), ref[mode])

    def test_zero_convention_and_early_exit(self):
        x = np.zeros((N, D))
        x[START:, 0] = 1.
        x[START+5] = -0.
        words = np.zeros(N, np.int32)
        words[START:] = 91
        ptr = np.arange(S+1, dtype=np.int32)
        ids = np.full(S, 91, np.int32)
        args = x, words, ptr, ids
        ref, _ = joint(*args, check=5)
        for mode in MODES:
            actual, seen = counted(mode, args)
            self.same(actual, ref[mode])
            assert_array_equal(actual[[0, 5]], 0.)
            assert_allclose(actual[1], 1./(.25 + D/(START+1)), rtol=0., atol=1.e-14)
            self.assertEqual(seen.products,
                             [int(mode != "E" and t != 5) for t in range(S)])
            empty = solve.trace(x, words, np.zeros_like(ptr), ids[:0], mode)
            self.assertEqual(empty.shape, (0, 3))

    def test_prefix_isolation_and_repeatability(self):
        args = generated()
        x, words, ptr, _ = args
        original = {mode: solve.trace(*args, mode) for mode in MODES}
        for mode in reversed(MODES):
            self.same(solve.trace(*args, mode), original[mode])
        j = 32
        words[START+j:] = 170
        x[START+j+1:] *= -1.
        end = ptr[j+1]
        for mode in MODES:
            current = solve.trace(*args, mode)
            self.same(current[:end], original[mode][:end])
            self.assertFalse(np.array_equal(current[end:], original[mode][end:]))

    def test_invalid_inputs(self):
        x, w, ptr, ids = generated()
        for mode in ("C8", "P", "full", None, 2, ["E"]):
            self.assertRaises(ValueError, solve.trace, x, w, ptr, ids, mode)
        for a in (x[:-1], x[:, :-1], x.astype(np.float32), np.ma.array(x)):
            self.assertRaises(ValueError, solve.trace, a, w, ptr, ids, "E")
        for a in (w[:-1], w.astype(np.int64)):
            self.assertRaises(ValueError, solve.trace, x, a, ptr, ids, "E")
        broken = ptr.copy()
        broken[3] = 0
        for a in (ptr[:-1], broken, ptr.astype(np.int64)):
            self.assertRaises(ValueError, solve.trace, x, w, a, ids, "E")
        for a in (ids[:-1], ids.astype(np.uint32)):
            self.assertRaises(ValueError, solve.trace, x, w, ptr, a, "E")
        original = ids[0]
        for bad in (-1, 248070, ids[1]):
            ids[0] = bad
            self.assertRaises(ValueError, solve.trace, x, w, ptr, ids, "C2")
        ids[0] = original
        for t in (0, START):
            saved = x[t].copy()
            for value in (np.nan, np.inf, np.finfo(float).tiny, np.finfo(float).max, 1.25):
                x[t] = 0.
                x[t, 0] = value
                self.assertRaises(ValueError, solve.trace, x, w, ptr, ids, "C4")
            x[t] = saved
            word, w[t] = w[t], 248070
            self.assertRaises(ValueError, solve.trace, x, w, ptr, ids, "E")
            w[t] = word
