"""Generated direct-solve, perturbation and single-mode work checks."""

from types import FunctionType, SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from prefix_ridge import Memory
from ridge_inverse import solve

N, D, S = 16384, 64, 256
START = N - S
MODES = ("I0", "I1")


def generated():
    rng = np.random.default_rng(1917)
    x = rng.standard_normal((N, D))
    x[:, :3] *= 3.
    x[:, 0] += 5.
    x /= np.linalg.norm(x, axis=1)[:, None]
    x[:1024] = x[0]
    x[3000:3400] = 0.
    x[START+3] = 0.
    words = rng.integers(0, 128, N, dtype=np.int32)
    words[START+31:START+33] = 201
    ptr, ids = [0], []
    for j in range(S):
        if j != 31:
            ids.extend(rng.choice(128, size=1+j%14, replace=False))
            ids.extend((201, 248069))
        ptr.append(len(ids))
    return x, words, np.asarray(ptr, np.int32), np.asarray(ids, np.int32)


def references(x):
    """Solve against the unchunked prompt and a fresh suffix product at every cut."""
    eye = np.eye(D)
    base = x[:START].T @ x[:START]
    for t, q in enumerate(x[START:]):
        past = x[START:START+t]
        gram = base + past.T @ past
        n = START+t
        exact = np.linalg.solve(.25*eye + (D/n)*gram, q)
        a = gram + 63.*eye
        p = np.linalg.solve(a, q)
        yield exact, (n/D)*p, (n/D)*(p - (t/(4*D))*np.linalg.solve(a, p))


def direct_signals(x, w, ids, z):
    expected = np.zeros((len(ids), 3))
    for i, token in enumerate(ids):
        loc = np.flatnonzero(w == token)
        if len(loc):
            dot = x[loc] @ z
            expected[i] = dot.sum()/np.sqrt(len(loc)), dot.mean(), dot[-1]
    return expected


def instrument(args, mode, diagnose):
    """Bind test-local counters. Never modify the reader or its dependencies."""
    status = SimpleNamespace(prefills=0, solves=0, products=0, commits=0, histories=0)

    class Matrix(np.ndarray):
        def __matmul__(self, vector):
            assert vector.shape == (D,)
            status.products += 1
            return np.asarray(self) @ vector

    class Observed(Memory):
        @classmethod
        def prefill(cls, keys, words, extra):
            status.prefills += 1
            assert len(keys) == len(words) == START and extra == S
            state = super().prefill(keys, words, extra)
            state._gram = state._gram.view(Matrix)
            status.pointer = state._gram.ctypes.data
            status.nbytes = state.nbytes
            status.memory = state
            return state

        def append(self, key, word):
            raise AssertionError("Gram append on inverse state")

        def read(self, *args, **kwargs):
            raise AssertionError("fresh solver on inverse state")

    def initial(matrix, target):
        status.solves += 1
        assert matrix.shape == (D, D)
        assert_array_equal(target, np.eye(D))
        return np.linalg.solve(np.asarray(matrix), target)

    class Numeric:
        linalg = SimpleNamespace(solve=initial)

        def empty(self, shape, *a, **kw):
            if shape == (S, D):
                status.histories += 1
            return np.empty(shape, *a, **kw)

        def __getattr__(self, name):
            return getattr(np, name)

    def commit(memory, key, word, p):
        t = status.commits
        assert memory.n == START+t
        assert status.products == (t+1)*(1 if mode == "I0" else 2)
        assert memory is status.memory
        assert int(word) == int(args[1][START+t])
        assert_array_equal(p, np.asarray(memory._gram) @ key)
        write(memory, key, word, p)
        assert memory.n == START+t+1
        assert memory._gram.ctypes.data == status.pointer
        assert memory.nbytes == status.nbytes
        assert_array_equal(memory._gram, memory._gram.T)
        status.commits += 1

    hooks = {**vars(solve), "Memory": Observed, "np": Numeric(), "_commit": commit}
    write = FunctionType(solve._commit.__code__, hooks)
    hooks["_initialize"] = FunctionType(solve._initialize.__code__, hooks)
    hooks["_direction"] = FunctionType(solve._direction.__code__, hooks)
    run = FunctionType(solve.trace.__code__, hooks)
    return run(*args, mode, diagnose=diagnose), status


class Inverse(unittest.TestCase):
    def test_direct_solutions_signals_and_error_bound_all_rows(self):
        args = generated()
        for a in args:
            a.setflags(write=False)
        x, w, ptr, ids = args
        got = [solve.trace(*args, name, diagnose=True) for name in MODES]
        for signals, vectors in got:
            for a, shape in ((signals, (len(ids), 3)), (vectors, (S, D))):
                self.assertEqual((a.dtype, a.shape), (np.float64, shape))
                self.assertTrue(a.flags.c_contiguous and np.isfinite(a).all())
            assert_array_equal(signals[ids == 248069], 0.)
            self.assertTrue(signals[ptr[33]-2].any())  # token accepted on empty list 31
        for t, (exact, z0, z1) in enumerate(references(x)):
            n = START+t
            rows = slice(ptr[t], ptr[t+1])
            for power, ((signals, vectors), z) in enumerate(zip(got, (z0, z1), strict=True), 1):
                expected = direct_signals(x[:n], w[:n], ids[rows], z)
                assert_allclose(signals[rows], expected, atol=1.e-11, rtol=0.)
                assert_allclose(vectors[t], z, atol=1.e-12, rtol=0.)
                # The ridge-only nullspace is worst case. A zero query must give zero.
                limit = ((t/START)**power + 1.e-12)*np.linalg.norm(exact)
                self.assertLessEqual(np.linalg.norm(vectors[t]-exact), limit)

    def test_bound_attained_on_unseen_axis(self):
        x = np.zeros((N, D))
        x[:START, 0] = 1.
        x[-1, 1] = 1.
        w = np.zeros(N, dtype=np.int32)
        ptr = np.zeros(S+1, np.int32)
        ids = np.empty(0, np.int32)
        for exponent, mode in enumerate(MODES, 1):
            signals, z = solve.trace(x, w, ptr, ids, mode, diagnose=True)
            self.assertEqual(signals.shape, (0, 3))
            assert_array_equal(z[:-1], 0.)
            exact = 4.*x[-1]
            self.assertAlmostEqual(np.linalg.norm(z[-1] - exact)/4.,
                                   ((S-1)/START)**exponent, places=14)
            self.assertEqual(z[-1, 1] > exact[1], mode == "I0")

    def test_one_initial_solve_and_same_inverse_writes(self):
        args = generated()
        x, w, _, _ = args
        reference = Memory.prefill(x, w, 0)
        seen = np.unique(w)
        original = reference._slot[seen]
        final = []
        for products, mode in enumerate(MODES, 1):
            result, work = instrument(args, mode, False)
            self.assertIs(type(result), np.ndarray)
            counts = work.prefills, work.solves, work.products, work.commits, work.histories
            self.assertEqual(counts, (1, 1, products*S, S, 0))
            memory = work.memory
            self.assertEqual(set(vars(memory)), set(vars(reference)))
            self.assertEqual(memory._used, reference._used)
            current = memory._slot[seen]
            for field in ("_count", "_sum", "_last"):
                compared = getattr(reference, field)[original]
                assert_array_equal(getattr(memory, field)[current], compared)
            reconstructed = (reference._gram + 63.*np.eye(D)) @ np.asarray(memory._gram)
            assert_allclose(reconstructed, np.eye(D), atol=1.e-12, rtol=0.)
            final.append(memory._gram.tobytes())
            self.assertEqual(result.tobytes(), solve.trace(*args, mode).tobytes())
            self.assertEqual(result.tobytes(), solve.trace(*args, mode, diagnose=True)[0].tobytes())
        self.assertEqual(*final)

    def test_strided_full_dictionary_and_diagonal_update(self):
        # Every accepted ID is novel. At each cut both earlier IDs share
        # the query's unit basis vector, and the current ID is still unseen.
        x = np.zeros((D, N)).T
        x[np.arange(N), np.arange(N) % D] = 1.
        w = np.arange(N, dtype=np.int32)
        ptr = np.arange(S+1, dtype=np.int32)*3
        ids = np.zeros(S*6, np.int32)[::2]
        t = np.arange(S)
        ids.reshape(S, 3)[:] = np.column_stack((t % D, START+t, START+t-D))
        diagonal = 63. + START//D + t//D
        for name in MODES:
            scale = (START+t)/D/diagonal
            if name == "I1":
                scale *= 1. - t/(4*D)/diagonal
            signals = solve.trace(x, w, ptr, ids, name).reshape(S, 3, 3)
            expected = np.repeat(scale[:, None], 3, axis=1)
            assert_allclose(signals[:, 0], expected, atol=1.e-14, rtol=0.)
            assert_allclose(signals[:, 2], expected, atol=1.e-14, rtol=0.)
            assert_array_equal(signals[:, 1], 0.)

    def test_prefix_isolation(self):
        args = generated()
        x, w, ptr, _ = args
        j = 32
        before = {name: solve.trace(*args, name, diagnose=True) for name in MODES}
        x[START+j+1:] *= -1.
        w[START+j:] = 0
        for mode, (signals, vectors) in before.items():
            changed, directions = solve.trace(*args, mode, diagnose=True)
            end = ptr[j+1]
            self.assertEqual(changed[:end].tobytes(), signals[:end].tobytes())
            self.assertEqual(directions[:j+1].tobytes(), vectors[:j+1].tobytes())
            self.assertFalse(np.array_equal(changed[end:], signals[end:]))

    def test_invalid_inputs(self):
        x, w, ptr, ids = generated()
        for mode in ("E", "C4", "I2", False, None):
            self.assertRaises(ValueError, solve.trace, x, w, ptr, ids, mode)
        self.assertRaises(ValueError, solve.trace, x, w, ptr, ids, "I0", diagnose=1)
        for bad in (x[:-1], x[:, :-1], np.ma.array(x), x.astype(np.float32)):
            self.assertRaises(ValueError, solve.trace, bad, w, ptr, ids, "I0")
        for bad in (w[:-1], w.astype(np.uint32)):
            self.assertRaises(ValueError, solve.trace, x, bad, ptr, ids, "I0")
        broken = ptr.copy()
        broken[5] = 1
        for bad in (ptr[:-1], ptr.astype(np.int64), broken):
            self.assertRaises(ValueError, solve.trace, x, w, bad, ids, "I1")
        for bad in (ids[:1], ids.astype(np.int64)):
            self.assertRaises(ValueError, solve.trace, x, w, ptr, bad, "I1")
        saved = ids[0]
        for value in (-1, 248070, ids[1]):
            ids[0] = value
            self.assertRaises(ValueError, solve.trace, x, w, ptr, ids, "I0")
        ids[0] = saved
        for t in (4, START):
            saved = x[t].copy()
            for value in (np.nan, np.inf, 1.25, np.finfo(float).tiny):
                x[t] = 0.
                x[t, 0] = value
                self.assertRaises(ValueError, solve.trace, x, w, ptr, ids, "I1")
            x[t] = saved
            saved = w[t]
            w[t] = 248070
            self.assertRaises(ValueError, solve.trace, x, w, ptr, ids, "I1")
            w[t] = saved
