"""Compare generated ragged dictionaries to separately normalized, complete vocabularies."""

import unittest

import numpy as np

from list_projection import PATHS, observe, project


def one(p, q, p_new, q_new, selected):
    return (
        np.array([p], np.float64),
        np.array([q], np.float64),
        np.array([p_new], np.float64),
        np.array([q_new], np.float64),
        np.array([selected], bool),
    )


def dense(p, q, indices, k):
    """Independent full-vocabulary reference for moderate, positive probabilities."""
    complement = np.setdiff1d(np.arange(len(p)), indices)
    old = complement[complement < k]
    unseen = np.arange(k, len(p))

    def assign(groups):
        answer = q.copy()
        for g in groups:
            if len(g):
                answer[g] = p[g] * (q[g].sum() / p[g].sum())
        return answer

    joint = assign([complement])
    split = assign([old, unseen])
    relative = (joint / p) / (joint[-1] / p[-1])
    weights = p * np.exp(np.clip(np.log(relative), -12.0, 12.0))
    return dict(J=joint, split=split, C=weights / weights.sum())


class ProjectionTest(unittest.TestCase):
    def test_normalized_finite_vocabulary_and_all_outcomes(self):
        rng = np.random.default_rng(92)
        n, width, vocab = 16, 9, 12
        p = rng.dirichlet(np.ones(vocab), size=n)
        q = rng.dirichlet(np.ones(vocab), size=n)
        sizes = np.arange(n) % (width + 1)
        known = np.arange(width)[None, :] < sizes[:, None]
        selected = (rng.random(known.shape) < 0.57) & known
        selected[1, 0] = True
        selected[4] = False
        selected[8] = known[8]
        old = np.arange(vocab)[None, :] < sizes[:, None]
        pn = (p * ~old).sum(1)
        qn = (q * ~old).sum(1)
        f = project(p[:, :width] * known, q[:, :width] * known, pn, qn, selected)
        self.assertEqual(PATHS, ("J", "split", "C"))
        self.assertEqual(tuple(f.known), PATHS)
        refs = [dense(p[i], q[i], np.flatnonzero(selected[i]), k) for i, k in enumerate(sizes)]
        for name in PATHS:
            full = np.stack([r[name] for r in refs])
            np.testing.assert_allclose(
                f.known[name], full[:, :width] * known, rtol=1e-13, atol=1e-15
            )
            np.testing.assert_allclose(f.new[name], (full * ~old).sum(1), rtol=1e-13, atol=1e-15)
            np.testing.assert_array_equal(f.known[name][~known], 0.0)
            np.testing.assert_allclose(f.known[name].sum(1) + f.new[name], 1.0, rtol=0, atol=2e-15)
        for key in ("input_mass_error", "mass_error", "tail_error"):
            self.assertLessEqual(f.diagnostics[key].max(), 2.0e-15)
        for y in range(vocab):
            ordinal = np.where(y < sizes, y, -1).astype(np.int32)
            got = observe(f, ordinal, -np.log(p[:, y]))
            for name in PATHS:
                target = np.array([r[name][y] for r in refs])
                np.testing.assert_allclose(got[name], -np.log(target), rtol=0.0, atol=1.0e-13)

    def test_simultaneous_upper_and_lower_tilts(self):
        # Both clips are active and must use a single joint normalizer.
        p = np.array([1.0e-15, 0.4, 0.2, 0.1, 0.3 - 1.0e-15])
        q = np.array([0.3, 1.0e-15, 0.1, 0.2, 0.4 - 1.0e-15])
        f = project(*one(p[:3], q[:3], p[3:].sum(), q[3:].sum(), [True, True, False]))
        expected = dense(p, q, np.array([0, 1]), 3)
        self.assertEqual(f.diagnostics["clipped_count"][0], 2)
        for name in PATHS:
            np.testing.assert_allclose(f.known[name][0], expected[name][:3], rtol=1.0e-13, atol=0.0)
            np.testing.assert_allclose(f.new[name][0], expected[name][3:].sum(), rtol=1.0e-13)
        for y in range(len(p)):
            obs = f.observe(np.array([y if y < 3 else -1]), -np.log(p[y : y + 1]))
            for name in PATHS:
                self.assertAlmostEqual(obs[name][0], -np.log(expected[name][y]), delta=1.0e-13)

    def test_tiny_complements_and_active_tilt_limits(self):
        # Both subtractions from one would erase a positive complement.
        p = np.array([[1.0, 2.0e-311], [0.7, 0.1]])
        q = np.array([[0.4, 0.2], [1.0, 3.0e-310]])
        pn = np.array([1.0e-311, 0.2])
        qn = np.array([0.4, 2.0e-310])
        mask = np.array([[True, False], [True, False]])
        f = project(p, q, pn, qn, mask)
        d = f.diagnostics
        np.testing.assert_allclose(d["native_tail"], [3e-311, 0.3], rtol=1e-12, atol=0)
        np.testing.assert_allclose(d["teacher_tail"], [0.6, 5e-310], rtol=1e-12, atol=0)
        np.testing.assert_allclose(f.known["J"][:, 1], [0.4, 5e-310 / 3], rtol=2e-12, atol=0)
        np.testing.assert_allclose(f.new["J"], [0.2, 2 * 5e-310 / 3], rtol=2e-12, atol=0)
        np.testing.assert_allclose(f.known["split"], q, rtol=1e-12, atol=0)
        np.testing.assert_allclose(f.new["split"], qn, rtol=1e-12, atol=0)
        np.testing.assert_array_equal(d["clipped_count"], [1, 1])
        self.assertTrue((d["max_abs_tilt"] > 700).all())
        np.testing.assert_array_equal(d["max_abs_clipped_tilt"], 12.0)
        # The tilt is relative to the complement, not an absolute output log ratio.
        ratio = (f.known["C"][:, 0] / p[:, 0]) / (f.new["C"] / pn)
        np.testing.assert_allclose(np.log(ratio), [-12.0, 12.0], rtol=0.0, atol=1e-12)
        scores = f.observe(np.array([1, 1]), -np.log(p[:, 1]))
        for key in PATHS:
            np.testing.assert_allclose(
                scores[key], -np.log(f.known[key][:, 1]), rtol=0.0, atol=1e-12
            )

    def test_no_listing_no_unlisted_known_and_empty_dictionary(self):
        p, q, pn, qn, mask = one([0.25, 0.125], [0.125, 0.375], 0.625, 0.5, [False, False])
        f = project(p, q, pn, qn, mask)
        for key in ("J", "C"):
            np.testing.assert_array_equal(f.known[key], p)
            np.testing.assert_array_equal(f.new[key], pn)
        np.testing.assert_allclose(f.known["split"], [[1 / 3, 1 / 6]], rtol=1e-15)
        np.testing.assert_array_equal(f.new["split"], qn)
        all_listed = project(p, q, pn, qn, ~mask)
        for key in ("J", "split"):
            np.testing.assert_array_equal(all_listed.known[key], q)
            np.testing.assert_array_equal(all_listed.new[key], qn)
        self.assertEqual(all_listed.diagnostics["native_old_tail"][0], 0.0)
        empty = project(*one([], [], 1.0, 1.0, []))
        for k, x in empty.observe(np.array([-1]), np.array([2000.0])).items():
            self.assertEqual(x[0], 2000.0)
            self.assertEqual(empty.known[k].shape, (1, 0))
            self.assertEqual(empty.new[k][0], 1.0)

    def test_log_scores_when_products_underflow(self):
        p = np.array([[1.0 - 1e-12, 1e-250], [0.8, 0.2]])
        q = np.array([[1.0, 1e-250], [1.0, 1e-300]])
        pn = np.array([1e-12, 1e-300])
        qn = np.array([1e-250, 1e-300])
        mask = np.array([[True, False], [True, False]])
        f = project(p, q, pn, qn, mask)
        self.assertEqual(f.known["J"][0, 1], 0.0)
        self.assertEqual(f.new["J"][1], 0.0)
        np.testing.assert_array_equal(f.diagnostics["underflow_count"], [1, 1])
        loss = observe(f, np.array([1, -1]), np.array([-np.log(1e-250), 2000.0]))
        # No minimum probability is substituted for the underflowed values.
        expected = [
            -np.log(1e-250) - np.log(2e-250) + np.log(1e-12),
            2000.0 - np.log(2e-300) + np.log(0.2),
        ]
        np.testing.assert_allclose(loss["J"], expected, rtol=0.0, atol=1e-12)
        for key in PATHS:
            self.assertTrue(np.isfinite(loss[key]).all())

    def test_drift_label_isolation_and_read_only_outputs(self):
        args = one([0.2, 0.3], [0.25, 0.5], 0.5, 0.25, [True, False])
        reference = project(*args)
        for i in (0, 2):
            args[i][:] *= 1.0 + 7.0e-11
        for i in (1, 3):
            args[i][:] *= 1.0 - 4.0e-11
        f = project(*args)
        self.assertAlmostEqual(f.diagnostics["input_mass_error"][0], 7.0e-11, delta=2e-16)
        for key in PATHS:
            np.testing.assert_allclose(f.known[key], reference.known[key], rtol=0.0, atol=3.0e-16)
            np.testing.assert_allclose(f.new[key], reference.new[key], rtol=0.0, atol=3.0e-16)
        old = np.array([0])
        new = np.array([-1])
        first = f.observe(old, -np.log(args[0][:, 0]) + 5.0e-6)
        other = f.observe(new, -np.log(args[2] / 3.0))
        self.assertAlmostEqual(first["J"][0], -np.log(0.25))
        self.assertAlmostEqual(other["split"][0], -np.log(0.25 / 3.0))
        with self.assertRaises(TypeError):
            project(*args, ordinals=old)
        for x in args:
            x.fill(0.0)
        for key, values in f.observe(old, -np.log([0.2])).items():
            np.testing.assert_array_equal(values, first[key])
            with self.assertRaises(ValueError):
                f.known[key][0, 0] = 0.0
        with self.assertRaises(TypeError):
            f.new["C"] = np.zeros(1)

    def test_exact_masking_and_invalid_inputs(self):
        args = one([0.4, 0.0], [0.5, 0.0], 0.6, 0.5, [True, False])
        for i, value in (
            (0, [[0.4, -0.1]]),
            (1, [[0.0, 0.5]]),
            (2, [0.0]),
            (3, [0.0]),
            (2, [0.600000001]),
            (3, [np.inf]),
            (1, [[np.nan, 0.0]]),
            (4, [[False, True]]),
        ):
            invalid = list(args)
            invalid[i] = np.array(value, dtype=args[i].dtype)
            with self.assertRaises(ValueError):
                project(*invalid)
        for i in range(5):
            invalid = list(args)
            invalid[i] = invalid[i].astype(np.float32)
            with self.assertRaises(ValueError):
                project(*invalid)
        with self.assertRaises(ValueError):
            project(*one([0.4, 0.0, 0.1], [0.2, 0.0, 0.2], 0.5, 0.6, [True, False, False]))
        f = project(*args)
        for idx, value in (
            ([1], [2.0]),
            ([-2], [1.0]),
            ([2], [1.0]),
            ([0], [0.3]),
            ([-1], [0.001]),
            ([False], [0.1]),
            ([-1], [np.inf]),
            ([0, 0], [1.0, 2.0]),
        ):
            with self.assertRaises(ValueError):
                f.observe(np.array(idx), np.array(value))
        adjusted = project(*one([0.2], [1e-15], 0.8, 1.0 - 1e-15, [True]))
        near = adjusted.observe(np.array([-1]), -np.log([0.8]) - 3e-6)
        self.assertLess(near["split"][0], 0.0)
        with self.assertRaises(ValueError):
            adjusted.observe(np.array([-1]), -np.log([0.8]) - 3e-5)


if __name__ == "__main__":
    unittest.main()
