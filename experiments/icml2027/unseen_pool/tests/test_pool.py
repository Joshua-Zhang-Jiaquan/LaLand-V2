"""Synthetic dense vocabulary oracle for the second-update crossings."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import competition
import sketch_law as law
from unseen_pool import pool

ARMS = tuple("SOFBMDU")
NUMERIC = ("listed", "residual", "logz", "adjustment", "scale", "delta")


def ids(items):
    return np.array(items, np.int32)


def fixture():
    rng = np.random.default_rng(947)
    native = rng.dirichlet(np.ones(11), size=6)
    top = ids(native.argmax(axis=1))
    lp = np.log(native)
    words, rest, ptr = [], [], [0]
    for i, width in enumerate((1, 8, 3, 7, 4, 5)):
        order = rng.permutation(11)
        chosen = rng.permutation([top[i], *order[order != top[i]][:width - 1]])
        words.extend(chosen)
        ptr.append(len(words))
        other = native[i].copy()
        other[chosen] = 0.
        rest.append(other.argmax())
    rows = np.repeat(np.arange(6), np.diff(ptr))
    x = rng.standard_normal((len(words), 40), dtype=np.float32)
    i = np.arange(6)
    b = law.Batch(ids(ptr), ids(words), lp[rows, words], x, top=top, high=lp[i, top],
                  residual_top=ids(rest), residual_high=lp[i, rest])
    params = tuple(rng.normal(0., .3, size=n) for n in (40, 1168, 1168, 1168))
    for a in (*params, b.ptr, b.words, b.X, b.logp):
        a.setflags(write=False)
    return b, native, params


def dense(native, words, features, arm, theta, once, fixed, update):
    """Expand actual unlisted words. Form hybrid distributions before pooling."""
    x = np.zeros((len(native), 40))
    x[words] = features
    mask = np.zeros(len(native), bool)
    mask[words] = True

    def distribution(logits):
        correction = np.where(mask, 12. * np.tanh(logits / 12.), 0.)
        mass = native * np.exp(correction)
        z = mass.sum()
        return mass / z, correction, np.log(z)

    raw = x @ theta
    if arm == "S":
        return distribution(raw)
    packed = {"O": once, "F": fixed}.get(arm, update)
    a, w, v, out = np.split(packed, (640, 896, 1152))
    h = np.tanh(x @ a.reshape(40, 16))

    def step(previous, weights):
        # Hidden vectors outside the list are zero. The full dense probabilities
        # nevertheless include all of those words in each softmax normalizer.
        pooled = weights @ h
        u = np.tanh(h + previous @ w.reshape(16, 16) + pooled @ v.reshape(16, 16))
        return u, distribution(raw + u @ out)

    p0 = distribution(raw)[0]
    state, first = step(h, p0)
    if arm == "O":
        return first
    p1 = first[0]
    if arm in ("F", "B"):
        weights = p0
    elif arm == "U":
        weights = p1
    else:
        # M borrows only the total from p1. D borrows only its proportions.
        total, within = (p1, p0) if arm == "M" else (p0, p1)
        weights = total.copy()
        weights[words] = within[words] / within[words].sum() * total[words].sum()
    return step(state, weights)[1]


class Pool(TestCase):
    def test_dense_distributions_rankings_and_observations(self):
        b, native, params = fixture()
        forecasts = pool.forecasts(b, *params)
        self.assertEqual(tuple(forecasts), ARMS)
        for arm, f in forecasts.items():
            self.assertIsInstance(f, law.Forecast)
            self.assertIs(f._batch, b)
            for name in (*NUMERIC, "pred"):
                self.assertFalse(getattr(f, name).flags.writeable)
            dense_rows = []
            for i in range(b.n):
                span = slice(b.ptr[i], b.ptr[i+1])
                words = b.words[span]
                q, delta, logz = dense(native[i], words, b.X[span], arm, *params)
                dense_rows.append(q)
                other = np.ones(len(q), bool)
                other[words] = False
                self.assertEqual(f.pred[i], q.argmax())
                self.assertAlmostEqual(f.logz[i], logz, places=12)
                self.assertAlmostEqual(f.residual[i], q[other].sum(), places=12)
                np.testing.assert_allclose(f.listed[span], q[words], rtol=0., atol=5e-13)
                np.testing.assert_allclose(f.delta[span], delta[words], rtol=0., atol=5e-13)
            # Observe each possible ID, covering listed and unlisted outcomes.
            dense_rows = np.array(dense_rows)
            for token in range(native.shape[1]):
                labels = np.full(b.n, token, np.int32)
                score = f.observe(labels, np.log(native[:, token]))
                np.testing.assert_allclose(score.nll, -np.log(dense_rows[:, token]),
                                           rtol=0., atol=5e-13)
                np.testing.assert_array_equal(score.hit, f.pred == labels)
                self.assertFalse(score.clipped.any())
        for left, right in ("BM", "BD", "MU", "DU", "MD"):
            gap = abs(forecasts[left].listed - forecasts[right].listed)
            self.assertGreater(gap.max(), 1e-6)

    def test_exact_frozen_paths_and_row_isolation(self):
        b, _, params = fixture()
        theta, once, fixed, update = params
        outputs = pool.forecasts(b, *params)
        original = {
            "S": law.predict(b, theta),
            "O": competition.predict(b, theta, once, "once"),
            "F": competition.predict(b, theta, fixed, "fixed"),
            "B": competition.predict(b, theta, update, "fixed"),
            "U": competition.predict(b, theta, update, "update"),
        }
        for arm, reference in original.items():
            for name in (*NUMERIC, "pred"):
                np.testing.assert_array_equal(getattr(outputs[arm], name), getattr(reference, name))
        x = b.X.copy()
        cut = b.ptr[-2]
        x[cut:] *= -2
        changed = law.Batch(b.ptr, b.words, b.logp, x)
        replay = pool.forecasts(changed, *params)
        for arm in ARMS:
            self.assertIsNone(replay[arm].pred)
            np.testing.assert_array_equal(outputs[arm].listed[:cut], replay[arm].listed[:cut])
            np.testing.assert_array_equal(outputs[arm].logz[:-1], replay[arm].logz[:-1])
        self.assertFalse(np.array_equal(outputs["M"].delta[cut:], replay["M"].delta[cut:]))

    def test_no_within_list_or_total_variation(self):
        b, _, params = fixture()
        out = pool.forecasts(b, *params)
        # The first row has one candidate. Its conditional share is identically one.
        self.assertNotAlmostEqual(out["B"].listed[0], out["U"].listed[0])
        for first, last in ("MU", "DB"):
            self.assertAlmostEqual(out[first].listed[0], out[last].listed[0], places=13)

        # A tiny positive native mass drift activates the original scaling rule.
        lp = np.log([.6500002, .35])
        full = law.Batch(ids([0, 2]), ids([4, 2]), lp, b.X[:2], top=ids([4]), high=lp[:1],
                         residual_top=ids([-1]), residual_high=np.array([-np.inf]))
        out = pool.forecasts(full, *params)
        for f in out.values():
            self.assertEqual(f.residual[0], 0.)
            self.assertAlmostEqual(f.adjustment[0], .0000002, places=14)
            self.assertAlmostEqual(f.scale[0], 1 / 1.0000002, places=14)
            self.assertAlmostEqual(f.listed.sum(), 1., places=14)
        for first, last in ("MB", "DU"):
            np.testing.assert_allclose(out[first].listed, out[last].listed, rtol=0., atol=2e-14)

    def test_tie_break_and_zero_readout(self):
        lp = np.full(4, np.log(.25))
        b = law.Batch(ids([0, 2, 4]), ids([4, 3, 4, 3]), lp, np.ones((4, 40), np.float32),
                      top=ids([3, 3]), high=lp[:2], residual_top=ids([1, 6]),
                      residual_high=lp[:2])
        rng = np.random.default_rng(91)
        p = rng.standard_normal(1168)
        p[-16:] = 0.
        for f in pool.forecasts(b, np.zeros(40), p, p, p).values():
            np.testing.assert_array_equal(f.pred, [1, 3])
            np.testing.assert_array_equal(f.listed, np.full(4, .25))

    def test_invalid_and_vanishing_mass(self):
        b, _, params = fixture()
        x = np.zeros((1, 40), np.float32)
        x[0, 0] = 1.
        zero = np.zeros(1168)
        empty = law.Batch(ids([0, 1, 1]), ids([7]), np.array([-1.]), x)
        with self.assertRaisesRegex(ValueError, "empty candidate list"):
            pool.forecasts(empty, *params)
        for logp in (-1000., -710.):
            tiny = law.Batch(ids([0, 1]), ids([7]), np.array([logp]), x)
            with self.assertRaisesRegex(ValueError, "vanishing listed mass"):
                pool.forecasts(tiny, np.zeros(40), zero, zero, zero)

        # First transition nearly suppresses a rare word, second transition recovers it.
        # A guard that examines only the final endpoints would miss the invalid crossing.
        rare = law.Batch(ids([0, 1]), ids([7]), np.array([-700.]), x)
        update = zero.copy()
        update[0], update[640], update[1152] = 1., -4., 1000.
        for mode in ("fixed", "update"):
            f = competition.predict(rare, np.zeros(40), update, mode)
            self.assertGreater(f.listed[0], np.finfo(float).tiny)
        with self.assertRaisesRegex(ValueError, "vanishing listed mass"):
            pool.forecasts(rare, np.zeros(40), zero, zero, update)

        for i in range(4):
            for bad in (np.float32, np.ma.array, lambda p: p[:-1],
                        lambda p: np.full_like(p, np.nan)):
                args = list(params)
                args[i] = bad(args[i])
                with self.subTest(index=i, mutation=bad), self.assertRaises(ValueError):
                    pool.forecasts(b, *args)
        strided = np.repeat(zero, 2)[::2]
        with self.assertRaises(ValueError):
            pool.forecasts(b, *params[:3], strided)
        overflow = np.full_like(zero, np.finfo(float).max)
        with self.assertRaises(ValueError):
            pool.forecasts(b, *params[:3], overflow)
        stale = law.Batch(b.ptr, b.words, b.logp.copy(), b.X)
        stale.logp[1] = -np.inf
        with self.assertRaises(ValueError):
            pool.forecasts(stale, *params)
        b._other_lp[0] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid residual ranking"):
            pool.forecasts(b, *params)

    def test_replay_rejects_changed_endpoint_fields(self):
        b, _, params = fixture()
        for endpoint in ("fixed", "update"):
            for name in (*NUMERIC, "pred"):
                def tamper(batch, theta, weights, mode):
                    f = competition.predict(batch, theta, weights, mode)
                    if weights is not params[-1] or mode != endpoint:
                        return f
                    changed = getattr(f, name).copy()
                    changed[0] += 1 if name == "pred" else 3e-12
                    return replace(f, **{name: changed})

                with self.subTest(endpoint=endpoint, field=name):
                    with patch.object(pool, "_predict", tamper), self.assertRaises(ValueError):
                        pool.forecasts(b, *params)

    def test_packed_block_and_window_boundaries(self):
        # Cross both the 13,107-candidate S block and 16,384-candidate competition window.
        rng = np.random.default_rng(133)
        n, width = 208, 79
        ptr = np.arange(n + 1, dtype=np.int32) * width
        words = np.tile(np.arange(width, dtype=np.int32), n)
        x = rng.standard_normal((len(words), 40), dtype=np.float32)
        lp = np.full(len(words), -np.log(200.))
        b = law.Batch(ptr, words, lp, x)
        params = tuple(rng.normal(0., .1, size=m) for m in (40, 1168, 1168, 1168))
        full = pool.forecasts(b, *params)
        native = np.full(200, 1. / 200)
        for i in (165, 166, 207):
            span = slice(ptr[i], ptr[i+1])
            for arm in "BMDU":
                q, delta, logz = dense(native, words[span], x[span], arm, *params)
                f = full[arm]
                np.testing.assert_allclose(f.listed[span], q[:width], rtol=0., atol=1e-13)
                np.testing.assert_allclose(f.delta[span], delta[:width], rtol=0., atol=1e-13)
                self.assertAlmostEqual(f.logz[i], logz, places=13)
