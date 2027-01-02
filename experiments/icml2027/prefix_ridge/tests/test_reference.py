"""Generated numerical and chronology checks. No stored inputs."""

from math import fsum, sqrt
from unittest import TestCase

import numpy as np

from prefix_ridge import reference


def _ids(values):
    return np.array(values, np.int32)


def _close(actual, expected, atol=1.e-12):
    if not np.allclose(actual, expected, atol=atol, rtol=0.):
        raise AssertionError((actual, expected))


class DirectReference(TestCase):
    def test_exact_three_distinct_solutions(self):
        # G = diag(7/4, 1, 1/4). The two-column stationary solution is
        # (7/2)q - 2Gq. This example also checks d/n, repeats and zero keys.
        k = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
        r = reference.solve(k, _ids([5, 5, 248069, 5]), np.array([1., 2., 2.])/3,
                            _ids([248069, 99, 5]))
        self.assertEqual(tuple(r), ("one", "two", "full"))
        exact = dict(one=(4/9, 8/9, 8/9), two=(0., 1., 2.), full=(4/21, 2/3, 8/3))
        for mode, expected in exact.items():
            v, f = r[mode]
            self.assertEqual((v.shape, f.shape), ((3,), (3, 3)))
            self.assertEqual((v.dtype, f.dtype), (np.float64, np.float64))
            _close(v, expected, 1e-14)
            x, y, _ = expected
            _close(f, [[x, x, x], [0., 0., 0.], [(x+y)/sqrt(3), (x+y)/3, 0.]], 1e-14)

    def test_empty_prefix_empty_candidates_and_zero_query(self):
        q = np.array([.6, 0., .8])
        out = reference.solve(np.empty((0, 3)), _ids([]), q, _ids([0, 1]))
        for v, f in out.values():
            self.assertTrue(np.array_equal(v, 4*q))
            self.assertEqual(f.shape, (2, 3))
            self.assertFalse(f.any())
        out["one"][0][0] = 99.
        self.assertTrue(np.array_equal(out["two"][0], 4*q))
        out = reference.solve(np.eye(3), _ids([0, 1, 2]), q, _ids([]))
        for v, f in out.values():
            _close(v, q/1.25)
            self.assertEqual(f.shape, (0, 3))
        out = reference.solve(np.eye(3), _ids([0, 1, 2]), np.zeros(3), _ids([0, 1, 2]))
        self.assertTrue(all(not v.any() and not f.any() for v, f in out.values()))

    def test_one_dimension_and_flat_spectrum(self):
        out = reference.solve(np.array([[1.], [-1.], [0.], [1.]]), _ids([0, 0, 2, 0]),
                              np.array([-1.]), _ids([0, 2, 1]))
        for v, f in out.values():
            _close(v, [-1.])
            _close(f, [[-1/sqrt(3), -1/3, -1.], [0.]*3, [0.]*3])
        q = np.array([1., 2., 3., 4.]) / sqrt(30)
        for keys, expected in ((np.eye(4), q/1.25), (np.zeros((4, 4)), 4*q)):
            out = reference.solve(keys, _ids([1, 1, 2, 0]), q, _ids([1, 0]))
            self.assertTrue(np.array_equal(out["one"][0], out["two"][0]))
            for v, _ in out.values():
                _close(v, expected)

    def test_rank_one_short_prefix_and_near_breakdown(self):
        # n < d fixes the scale at one. The key belongs to a word outside
        # the candidate list, but its direction must still affect the solve.
        k = np.array([[1., 0., 0.]])
        for shift in (.8, 1.e-9):
            q = np.array([sqrt(1-shift**2), shift, 0.])
            r = reference.solve(k, _ids([5]), q, _ids([0]))
            target = q * [.8, 4., 4.]
            self.assertGreater(abs(r["one"][0][1] - target[1]), 1e-9)
            _close(r["two"][0], target, 1e-14)
            _close(r["full"][0], target, 1e-14)
            self.assertTrue(all(not row.any() for _, row in r.values()))

    def test_committed_prefix_only_and_candidate_order(self):
        raw = np.zeros((12, 6))
        raw[::2, ::2] = np.tile(np.eye(3), (2, 1))
        words = _ids([1, 7, 1, 8, 6, 9, 5, 5, 4, 8, 0, 0])
        keys, ids = raw[::2, ::2], words[::2]
        q = np.array([.6, .8, 0.])
        candidates = _ids([1, 5, 3])
        before = reference.solve(keys[:3], ids[:3], q, candidates)
        _close(before["full"][1][0], [1.12/sqrt(2), .56, .64])
        self.assertTrue(np.all(before["full"][1][1:] == 0))
        after = reference.solve(keys[:4], ids[:4], q, candidates)
        self.assertGreater(after["full"][1][1, 2], 0.)
        keys[3:] = np.nan
        ids[3:] = -1
        for x in (keys, ids, q, candidates):
            x.setflags(write=False)
        again = reference.solve(keys[:3], ids[:3], q, candidates[::-1])
        for name, (v, f) in before.items():
            self.assertTrue(np.array_equal(v, again[name][0]))
            self.assertTrue(np.array_equal(f, again[name][1][::-1]))

    def test_stationarity_span_and_features(self):
        gen = np.random.default_rng(829)
        for n, d in ((2, 5), (8, 3), (13, 13), (64, 16), (32, 3), (96, 64)):
            k = gen.normal(size=(n, d))
            k /= np.linalg.norm(k, axis=1, keepdims=True)
            k[1::7] = 0.
            k[2::5] = k[0]
            ids = gen.integers(0, 7, size=n, dtype=np.int32)
            q = gen.normal(size=d)
            q /= np.linalg.norm(q)
            candidates = _ids([9, 0, 6, 5, 1])
            results = reference.solve(k, ids, q, candidates)
            gram = .25*np.eye(d)
            for key in k:
                gram += min(1., d/n) * np.outer(key, key)
            energies = []
            eigenvalues, eigenvectors = np.linalg.eigh(gram)
            _close(results["full"][0], eigenvectors @ ((eigenvectors.T @ q) / eigenvalues))
            for mode, (v, f) in results.items():
                residual = gram @ v - q
                energies.append(.5 * (v @ gram @ v) - q @ v)
                if mode == "full":
                    _close(residual, np.zeros_like(q))
                else:
                    span = np.column_stack([q] if mode == "one" else [q, gram @ q])
                    _close(span.T @ residual, np.zeros(span.shape[1]))
                    _close(span @ np.linalg.lstsq(span, v, rcond=None)[0], v)
                for word, row in zip(candidates, f, strict=True):
                    dots = [v @ u for w, u in zip(ids, k, strict=True) if w == word]
                    a = len(dots)
                    expected = [fsum(dots)/sqrt(a), fsum(dots)/a, dots[-1]] if a else [0.]*3
                    _close(row, expected)
            self.assertTrue(np.all(np.diff(energies) < 1e-12))

    def test_reject_malformed_inputs(self):
        args = [np.eye(2), _ids([0, 0]), np.array([1., 0.]), _ids([0, 248069])]
        for index, bad in (
            (0, np.eye(2, dtype=np.float32)), (0, np.ma.array(np.eye(2))),
            (0, np.zeros((2, 0))), (0, np.ones(2)), (0, .9*np.eye(2)),
            (0, np.full((2, 2), np.inf)), (1, _ids([0])), (1, _ids([0, -1])),
            (1, np.zeros(2, np.int64)), (2, np.zeros(3)), (2, np.array([1.e-200, 0.])),
            (2, np.array([np.nan, 0.])), (2, np.ones(2)), (3, _ids([1, 1])),
            (3, _ids([248070])), (3, _ids([-1])), (3, np.zeros((1, 1), np.int32)),
        ):
            trial = args.copy()
            trial[index] = bad
            with self.subTest(field=index), self.assertRaises(ValueError):
                reference.solve(*trial)
