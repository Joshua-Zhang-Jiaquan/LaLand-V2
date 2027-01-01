import math
import unittest
from fractions import Fraction as F

import numpy as np

from horizon_oracle import reference
from suffix_cache.engine import score

N = 256
WIDTHS = (4096, 266240, 524288)


def specimen():
    """Synthetic postings with independently known probability and all four bins."""
    rng = np.random.default_rng(103)
    lengths = (0, 4, 7, 8, 15, 16)
    y = rng.integers(0, 4, N)
    p = np.array([-math.log((i + 1) / 10) for i in y])
    rows = []
    for h, width in enumerate(WIDTHS):
        seq = []
        for i in range(N):
            best = lengths[(3 * h + i) % len(lengths)]
            if not best:
                seq.append(())
                continue
            top = width - N + i - 1
            seq.append(tuple(
                (top - j, int(rng.integers(4)), best if j else max(4, best - 1))
                for j in range(4)
            ))
        rows.append(seq)
    return rows, y, p


def exact(rows, y, steps):
    """Direct products and normalization of rational probabilities, no log losses."""
    child = [[F(1)] * 2 for _ in range(3)]
    global_weights = [F(1)] * 3
    groups = [[F(1)] * 3 for _ in range(4)]
    selector = [F(1)] * 2

    def update(weights, likelihoods):
        mass = sum(weights)
        for k, z in enumerate(likelihoods):
            weights[k] *= z
        return sum(weights) / mass

    answers = []
    for i in range(steps):
        label = int(y[i])
        p = F(label + 1, 10)
        predictions = []
        for j in range(3):
            row = rows[j][i]
            max_length = max((v[2] for v in row), default=0)
            ids = [v[1] for v in row if v[2] == max_length]
            q = (p + F(ids.count(label), len(ids))) / 2 if ids else p
            predictions.append(update(child[j], (p, q)))
        length = max((item[2] for item in rows[2][i]), default=0)
        k = 0 if not length else 1 if length < 8 else 2 if length < 16 else 3
        joint = update(global_weights, predictions)
        conditional = update(groups[k], predictions)
        final = update(selector, (joint, conditional))
        answers.append([*predictions, sum(predictions) / 3, joint, conditional, final])
    return np.array([[-math.log(p) for p in row] for row in answers]).T


class Reference(unittest.TestCase):
    def test_exact_products_and_bin_boundaries(self):
        rows, y, p = specimen()
        actual = reference(rows, y, p)
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, (7, N))
        self.assertTrue(actual.flags.c_contiguous)
        np.testing.assert_allclose(actual[:, :24], exact(rows, y, 24), rtol=0, atol=1e-14)
        self.assertFalse(np.array_equal(actual[4], actual[5]))
        self.assertFalse(np.array_equal(actual[4], actual[3]))

    def test_abstention_multiplicity_and_shorter_match(self):
        rows = [[()] * N for _ in range(3)]
        y = [0] * N
        p = np.geomspace(1e-20, 1e4, N)
        np.testing.assert_array_equal(reference(rows, y, p), np.tile(p, (7, 1)))
        p[0] = math.log(5)
        # The newest posting is shorter. Repeated winning successors both count.
        rows[1][0] = ((60, 1, 7), (52, 0, 8), (44, 0, 8), (23, 2, 8))
        losses = reference(rows, y, p)
        expected = (3 / 5 + 2 / 3) / 4
        post = (expected + 2 / 5) / 3
        np.testing.assert_allclose(
            np.exp(-losses[:, 0]), [1 / 5, expected, 1 / 5, post, post, post, post],
            rtol=0, atol=2e-15,
        )
        np.testing.assert_array_equal(losses[:, 1:], np.tile(p[1:], (7, 1)))

    def test_suffix_cache_and_every_prefix(self):
        rows, y, p = specimen()
        answer = reference(rows, y, p)
        for h in range(3):
            original, _ = score(p, y, rows[h])
            np.testing.assert_allclose(answer[h], original[2], atol=1e-12, rtol=0)
            for expert in (p, original[0]):
                self.assertLessEqual(np.cumsum(answer[h] - expert).max(), math.log(2) + 1e-12)
        for h in range(3):
            self.assertLessEqual(np.cumsum(answer[4] - answer[h]).max(), math.log(3) + 1e-12)
        lengths = np.array([max((v[2] for v in r), default=0) for r in rows[2]])
        for lo, hi in ((0, 0), (4, 7), (8, 15), (16, 16)):
            idx = (lengths >= lo) & (lengths <= hi)
            for h in range(3):
                regret = np.cumsum(answer[5, idx] - answer[h, idx])
                self.assertLessEqual(regret.max(), math.log(3) + 1e-12)
        for h in (4, 5):
            self.assertLessEqual(np.cumsum(answer[6] - answer[h]).max(), math.log(2) + 1e-12)
        self.assertLessEqual(np.cumsum(answer[4] - p).max(), math.log(2) + 1e-12)
        self.assertLessEqual(np.cumsum(answer[6] - p).max(), math.log(4) + 1e-12)
        # Even on arbitrary nonnested inputs the mean child NLL bounds the
        # NLL of each posterior and the equal mixture on every prefix.
        cumulative = np.cumsum(answer, axis=1)
        mean_child = cumulative[:3].mean(axis=0)
        self.assertLessEqual((cumulative[3:] - mean_child).max(), 1e-12)
        self.assertLessEqual(np.cumsum(answer - p, axis=1).max(), math.log(2) + 1e-12)

    def test_tight_neural_regret(self):
        y = np.zeros(N, dtype=int)
        p = np.zeros(N)
        row = ((18, 1, 8),)
        all_wrong = [[row] * N for _ in range(3)]
        cumulative = np.cumsum(reference(all_wrong, y, p), axis=1)
        expected = math.log(2) - np.log1p(np.exp2(-np.arange(1, N + 1)))
        np.testing.assert_allclose(cumulative, np.tile(expected, (7, 1)), atol=1e-14, rtol=0)
        np.testing.assert_allclose(cumulative[:, -1], math.log(2), atol=1e-14, rtol=0)

    def test_nested_histories_tight_child_regret(self):
        # Four bins, with shared abstention on the first. In each active
        # bin the remote longer match is wrong while the local match is right.
        rows = [[()] * N for _ in range(3)]
        for i, length in ((1, 5), (3, 8), (6, 16)):
            for h, width in enumerate(WIDTHS):
                end = width - N + i
                local = ((end - 70, 1, 4),)
                remote = ((end - 7000, 0, length),)
                rows[h][i] = local + remote if h else local
        answer = reference(rows, [1] * N, np.full(N, 120.0))
        seen = np.cumsum(np.isin(np.arange(N), (1, 3, 6)))
        global_bound = np.where(seen, math.log(3), 0)
        conditional_bound = seen * math.log(3)
        final_bound = math.log(2) - np.logaddexp(-global_bound, -conditional_bound)
        self.assertAlmostEqual(final_bound[-1], math.log(27 / 5), places=14)
        for arm, bound in zip((4, 5, 6), (global_bound, conditional_bound, final_bound)):
            regret = np.cumsum(answer[arm] - answer[:3], axis=1)
            self.assertLessEqual((regret - bound).max(), 1e-12)
            np.testing.assert_allclose(regret[0], bound, atol=1e-13, rtol=0)

    def test_extreme_wrong_then_correct(self):
        # After 200 misses the Q/P prior odds are 2^-200. Even those odds
        # dominate the neural probability of exp(-1e6) on a later correct hit.
        row = ((80, 1, 16),)
        rows = [[row] * N for _ in range(3)]
        y = [0] * 200 + [1] * 56
        base = np.full(N, 1e6)
        out = reference(rows, y, base)
        self.assertTrue(np.isfinite(out).all() and (out >= 0).all())
        np.testing.assert_allclose(out[:, 200], 201 * math.log(2), atol=1e-12, rtol=0)
        np.testing.assert_allclose(out[:, 201:], math.log(2), atol=1e-14, rtol=0)
        base.fill(999.0)
        original, _ = score(base, y, rows[0])
        np.testing.assert_allclose(reference(rows, y, base)[0], original[2], atol=1e-10, rtol=0)

    def test_current_token_normalizes_and_future_cannot_change_scores(self):
        rows, y, p = specimen()
        old = reference(rows, y, p)
        for k in (0, 8, 64, 113, 255):
            masses = []
            cropped = [history[:k + 1] + [()] * (N - k - 1) for history in rows]
            for token in range(4):
                alt, base = y.copy(), p.copy()
                alt[k:] = token
                base[k:] = -math.log((token + 1) / 10)
                new = reference(cropped, alt, base)
                np.testing.assert_array_equal(new[:, :k], old[:, :k])
                if token == y[k]:
                    np.testing.assert_array_equal(new[:, k], old[:, k])
                masses.append(np.exp(-new[:, k]))
            np.testing.assert_allclose(np.sum(masses, axis=0), 1, atol=2e-15, rtol=0)

    def test_bad_inputs(self):
        rows, y, p = specimen()
        for args in (
            (rows[:2], y, p), (rows + rows[:1], y, p), ([*rows[:2], rows[2][:-1]], y, p),
            (rows, y[:-1], p), (rows, y, p[:-1]), (rows, y[:, None], p),
            (rows, y, p[:, None]), (rows, [True] * N, p), (rows, [-1] * N, p),
            (rows, [248070] * N, p), (rows, y, [False] * N), (rows, y, -p),
            (rows, y, p + np.inf), (rows, y, p + np.nan),
        ):
            with self.assertRaises(ValueError):
                reference(*args)
        for h, width in enumerate(WIDTHS):
            for row in (
                ((5, 1, 6),), ((width - N, 1, 4),), ((10, 1, 4), (10, 1, 4)),
                ((6, 1, 4), (7, 2, 4)), ((20, 1, 3),), ((20, 1, 17),),
                ((20, 248070, 4),), ((20, -1, 4),), ((20, 1, 4.0),), ((20, 1),),
                ((20, True, 4),), tuple((20 - i, 1, 4) for i in range(5)),
            ):
                bad = [history.copy() for history in rows]
                bad[h][0] = row
                with self.assertRaises(ValueError):
                    reference(bad, y, p)
