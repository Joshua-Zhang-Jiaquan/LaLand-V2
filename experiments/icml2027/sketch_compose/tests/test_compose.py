"""Generated, independently enumerated native vocabularies only."""

from dataclasses import replace
import json
from unittest import TestCase

import numpy as np

from sketch_law import Batch, Forecast, predict
from sketch_compose import compose


def head(lp, rows, winner=0, reserved=1):
    n = len(rows)
    ptr = np.cumsum([0]+[len(row) for row in rows], dtype=np.int32)
    words = np.array([w for row in rows for w, _ in row], np.int32)
    x = np.array([v for row in rows for _, v in row], np.float32)[:, None]
    rank = {}
    if winner is not None:
        top = np.broadcast_to(np.int32(winner), (n,)).copy()
        other = np.broadcast_to(np.int32(reserved), (n,)).copy()
        rank = dict(top=top, high=lp[np.arange(n), top], residual_top=other,
                    residual_high=np.where(other < 0, -np.inf, lp[np.arange(n), other]))
    batch = Batch(ptr, words, lp[np.repeat(np.arange(n), np.diff(ptr)), words], x, **rank)
    return predict(batch, np.ones(1))


def row(lp, ids, **kwargs):
    return head(lp, [[(w, 0.) for w in ids]], **kwargs)


class Generated(TestCase):
    def test_dense_reference_every_word_and_row(self):
        rng = np.random.default_rng(12077)
        n, v = 23, 33
        p = rng.dirichlet(np.ones(v), size=n)
        lp = np.log(p)
        order = np.argsort(-p, axis=1)
        configs = [[], [], []]
        full = np.zeros((3, n, v))
        for j, ranking in enumerate(order):
            top = ranking[0]
            extra = ranking[2:]
            lexical = rng.choice(extra, size=j % 9, replace=False)
            reader = rng.choice(extra, size=j % 12 + 1, replace=False)
            local = reader[:len(reader)//2]
            for k, words in enumerate((lexical, local, reader)):
                chosen = rng.permutation(np.r_[top, words])
                raw = rng.normal(scale=4., size=len(chosen)).astype(np.float32)
                configs[k].append(list(zip(chosen, raw, strict=True)))
                full[k, j, chosen] = 12.*np.tanh(raw.astype(float)/12.)
        parts = [head(lp, cfg, order[:, 0], order[:, 1]) for cfg in configs]
        output, work = compose(*parts)
        self.assertIsInstance(output, Forecast)
        self.assertEqual(work, json.loads(json.dumps(work, allow_nan=False)))
        raw = full[0] + (full[2]-full[1])
        delta = np.clip(raw, -12., 12.)
        dense = p*np.exp(delta)
        z = dense.sum(axis=1)
        dense /= z[:, None]
        pred = dense.argmax(axis=1)
        self.assertEqual(work["rows"], n)
        self.assertEqual(work["clipped_entries"], int((abs(raw) > 12).sum()))
        self.assertEqual(work["clipped_rows"], int((abs(raw) > 12).any(axis=1).sum()))
        self.assertEqual(work["listed"], len(output.listed))
        np.testing.assert_allclose(output.logz, np.log(z), atol=2e-14, rtol=0.)
        np.testing.assert_array_equal(output.pred, pred)
        for j in range(n):
            lo, hi = output._batch.ptr[j:j+2]
            words = sorted({w for cfg in configs for w, _ in cfg[j]})
            np.testing.assert_array_equal(output._batch.words[lo:hi], words)
            np.testing.assert_array_equal(output.delta[lo:hi], delta[j, words])
            np.testing.assert_allclose(output.listed[lo:hi], dense[j, words], atol=2e-14, rtol=0.)
            expected = sum(dense[j, w] for w in range(v) if w not in words)
            self.assertAlmostEqual(output.residual[j], expected, places=13)
        for w in range(v):
            score = output.observe(np.full(n, w, np.int32), lp[:, w])
            np.testing.assert_allclose(score.nll, -np.log(dense[:, w]), atol=2e-13, rtol=0.)
            np.testing.assert_array_equal(score.hit, pred == w)
        for a in (output.listed, output.residual, output.logz, output.adjustment, output.scale,
                  output.delta, output.pred):
            self.assertFalse(a.flags.writeable)

    def test_thin_tied_and_empty_residual(self):
        lp = np.log(np.full((1, 4), .25))
        thin = row(lp, [3], winner=3, reserved=0)
        same, work = compose(thin, thin, thin)
        self.assertEqual(same.pred[0], 0)
        self.assertEqual(work["max_listed"], 1)
        tied = head(lp, [[(3, 1.), (1, 1.)]], winner=3, reserved=0)
        out, _ = compose(tied, thin, thin)
        self.assertEqual(out.pred[0], 1)
        point = row(np.zeros((1, 1)), [0], reserved=-1)
        exact, _ = compose(point, point, point)
        self.assertEqual(exact.residual[0], 0.)
        self.assertEqual(exact.listed[0], 1.)
        self.assertEqual(exact.observe(np.int32([0]), np.float64([0.])).nll[0], 0.)

    def test_local_cancellation_and_zero_filled_slots(self):
        lp = np.log([[.40, .27, .18, .10, .05]])
        original = head(lp, [[(4, 1.7), (0, -.3)]])
        local = head(lp, [[(2, .1), (0, 1.)]])
        reader = head(lp, [[(0, 1.), (2, .1), (3, 0.)]])
        out, work = compose(original, local, reader)
        np.testing.assert_array_equal(out._batch.words, [0, 2, 3, 4])
        np.testing.assert_array_equal(out.delta, [original.delta[1], 0., 0., original.delta[0]])
        self.assertEqual(work["clipped_entries"], 0)
        for i in range(5):
            a = np.int32([i]), lp[:, i]
            self.assertAlmostEqual(out.observe(*a).nll[0], original.observe(*a).nll[0], places=13)

    def test_both_clip_directions_and_exact_limit(self):
        lp = np.log(np.full((2, 5), .2))
        def make(pos, neg):
            return head(lp, [[(0, pos), (2, neg), (3, 1000.)], [(0, -1000.)]])
        a, b = make(1000., -1000.), make(-1000., 1000.)
        out, work = compose(a, b, a)
        np.testing.assert_array_equal(out.delta, [12., -12., 12., -12.])
        self.assertEqual((work["clipped_entries"], work["clipped_rows"]), (2, 1))

    def test_union_recomputes_rounding_adjustment(self):
        lp = np.log([[1.-1.5e-6, 1.e-6, 1.e-6, 1.e-6]])
        parts = row(lp, [0, 2]), row(lp, [0]), row(lp, [3, 0])
        for item in parts:
            self.assertEqual(item.adjustment[0], 0.)
        out, work = compose(*parts)
        self.assertEqual(work["adjusted_rows"], 1)
        self.assertAlmostEqual(work["max_adjustment"], 5.e-7, places=14)
        self.assertEqual(work["sum_adjustment"], work["max_adjustment"])
        self.assertAlmostEqual(out.scale[0], 1./(1.+5.e-7), places=14)
        self.assertEqual(out.residual[0], 0.)
        self.assertAlmostEqual(out.listed.sum(), 1., places=14)
        self.assertAlmostEqual(out.observe(np.int32([0]), lp[:, 0]).nll[0],
                               -lp[0, 0]+np.log1p(5.e-7), places=14)
        too_much = np.log([[1.-1.6e-6, 1.8e-6, 1.8e-6, 1.8e-6]])
        a, b, c = row(too_much, [0, 2]), row(too_much, [0]), row(too_much, [0, 3])
        with self.assertRaisesRegex(ValueError, "excess native listed mass"):
            compose(a, b, c)

    def test_rounded_word_and_exact_observation(self):
        lp = np.array([[-1., -2.00000005, -2.]])
        exact = np.array([-2.00000006])
        self.assertEqual(exact.astype(np.float32)[0], lp[0, 2])
        short = row(lp, [0])
        out, _ = compose(row(lp, [0, 2]), short, short)
        self.assertAlmostEqual(out.observe(np.int32([2]), exact).nll[0], -exact[0])
        with self.assertRaisesRegex(ValueError, "target disagrees"):
            out.observe(np.int32([2]), np.array([-2.1]))

    def test_widths_and_subset(self):
        lp = np.log(np.full((1, 146), 1./146))

        def make(ids):
            return row(lp, ids, winner=1, reserved=0)

        global_ids = list(range(1, 48))
        local_ids = list(range(1, 16))+list(range(48, 80))
        readers = list(range(1, 16))+list(range(48, 144))
        a, b, c = map(make, (global_ids, local_ids, readers))
        self.assertEqual(compose(a, b, c)[1]["max_listed"], 143)
        for wrong in ((make(global_ids+[48]), b, c), (a, make(local_ids+[80]), c),
                      (a, b, make(readers+[144])), (make(global_ids[:14]+global_ids[15:]+[144]), b, c),
                      (a, make([1, 16]), c)):
            with self.assertRaises(ValueError):
                compose(*wrong)

    def test_reject_conflicting_metadata_and_scores(self):
        lp = np.log([[.25, .25, .125, .125, .125]])
        regular = row(lp, [0, 2])
        for wrong in (None, row(lp, [0, 2], winner=None), row(lp, [0, 2], reserved=3),
                      replace(regular, pred=None), replace(regular, delta=np.array([0., np.nan])),
                      replace(regular, delta=np.array([12.01, 0.]))):
            with self.assertRaises(ValueError):
                compose(wrong, regular, regular)
        for col in (0, 1, 2):
            changed = lp.copy()
            changed[0, col] = np.nextafter(lp[0, col], 0. if col == 0 else -np.inf)
            with self.assertRaises(ValueError):
                compose(regular, regular, row(changed, [0, 2]))
        tied = np.log(np.full((1, 5), .2))
        with self.assertRaises(ValueError):
            compose(row(tied, [0, 2]), row(tied, [0, 2]), row(tied, [0, 2], winner=2))
        with self.assertRaises(ValueError):
            compose(regular, regular, head(np.repeat(lp, 2, axis=0), [[(0, 0.)]]*2))
        lp = np.log([[.5, .1, .3, .1]])
        with self.assertRaisesRegex(ValueError, "reserved maximum"):
            compose(row(lp, [0, 2]), row(lp, [0]), row(lp, [0]))
