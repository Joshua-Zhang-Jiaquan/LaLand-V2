"""Generated grouped inputs checked against explicit per-word predictions."""

from unittest import TestCase

import numpy as np

from query_blend.forecast import assess


def generated(dtype):
    rng = np.random.default_rng(442033)
    ids = np.array([45, 7, 13, 59, 19], np.int32)
    groups = [[61, 17, 4], [65, 32, 37, 55], [90], [76, 95, 16, 60, 85]]
    order = list(ids) + sum(groups, [])
    t, v, g = 63, len(ids), len(groups)
    raw = rng.dirichlet(np.ones(len(order)), size=t).astype(dtype)
    z = rng.uniform(.05, 3., (t, len(order)))
    scale = rng.uniform(.1, 2., (t, g))
    rest = np.empty((t, g), dtype)
    peak = np.empty_like(rest)
    top = np.empty((t, g), np.int64)
    for j, members in enumerate(groups):
        cols = [order.index(w) for w in members]
        p = raw[:, cols]
        rest[:, j] = p.sum(1)
        peak[:, j] = p.max(1)
        top[:, j] = np.asarray(members)[p.argmax(1)]
        z[:, cols] = scale[:, j:j+1]
    z /= (z*raw).sum(1, keepdims=True)
    scale = z[:, [order.index(a[0]) for a in groups]].astype(dtype)
    words = (z[:, :v]*raw[:, :v]).astype(dtype)
    positions = rng.integers(v, size=(t, 9), dtype=np.int16)
    positions[:, 1] = positions[:, 0]
    valid = rng.uniform(size=positions.shape) > .3
    valid[:, :2] = True
    positions[~valid] = -99
    probs = rng.uniform(size=(t, 10))
    probs[:, 1:][~valid] = 0.
    probs = (probs/probs.sum(1, keepdims=True)).astype(dtype)
    label = np.full(t, -1, np.int32)
    fresh = label.copy()
    gold = np.array([order[i % len(order)] for i in range(t)], np.int64)
    base = np.empty(t, dtype)
    expected = {k: [] for k in ("contextual", "sparse", "mix")}
    priority = sorted(sum(groups, [])) + list(ids)
    for i, y in enumerate(gold):
        native = {w: float(p) for w, p in zip(order, raw[i], strict=True)}
        base[i] = native[y]
        if y in ids:
            label[i] = order.index(y)
        else:
            fresh[i] = next(j for j, group in enumerate(groups) if y in group)
        c = dict(zip(ids, map(float, words[i]), strict=True))
        for j, group in enumerate(groups):
            for w in group:
                c[w] = native[w] * float(scale[i, j])
        s = {w: float(probs[i, 0])*native[w] for w in order}
        for j in range(9):
            if valid[i, j]:
                s[ids[positions[i, j]]] += float(probs[i, j+1])
        mix = {w: (3*c[w]+s[w])/4 for w in order}
        for name, dist in (("contextual", c), ("sparse", s), ("mix", mix)):
            expected[name].append((-np.log(dist[y]), max(priority, key=dist.get) == y))
    args = dict(native=raw[:, :v], ids=ids, rest=rest, peak=peak, top=top, words=words, scale=scale,
                position=positions, valid=valid, probs=probs, label=label, fresh=fresh,
                base=base, gold=gold)
    return args, expected


def one():
    return dict(native=np.array([[.25, .25]]), ids=np.array([8, 1]), rest=np.array([[.5]]),
                peak=np.array([[.5]]), top=np.array([[9]]), words=np.array([[.125, .125]]),
                scale=np.array([[1.5]]), position=np.array([[1, 1, 100000]]),
                valid=np.array([[True, True, False]]), probs=np.array([[.25, .375, .375, 0.]]),
                label=np.array([1]), fresh=np.array([-1]), base=np.array([.25]), gold=np.array([1]))


class Forecast(TestCase):
    def test_dense_oracle_both_precisions(self):
        for dtype in (np.float32, np.float64):
            args, expected = generated(dtype)
            for a in args.values():
                a.flags.writeable = False
            actual = assess(**args)
            self.assertEqual(set(actual), set(expected))
            for k, rows in expected.items():
                loss, hit = actual[k]
                self.assertEqual((loss.dtype, hit.dtype), (np.float64, np.bool_))
                self.assertEqual((loss.shape, hit.shape), ((63,), (63,)))
                nll, correct = zip(*rows, strict=True)
                np.testing.assert_allclose(loss, nll, rtol=0., atol=5e-14)
                np.testing.assert_array_equal(hit, correct)

    def test_duplicate_and_invalid_ordinals(self):
        row = one()
        out = assess(**row)
        for k, mass, wins in (("contextual", .125, False), ("sparse", .8125, True),
                               ("mix", .296875, False)):
            self.assertAlmostEqual(out[k][0][0], -np.log(mass))
            self.assertEqual(out[k][1][0], wins)
        row["position"][0, 2] = -1
        for k, pair in assess(**row).items():
            np.testing.assert_array_equal(pair, out[k])

    def test_three_tie_rules(self):
        row = one()
        row.update(probs=np.array([[1., 0., 0., 0.]]), rest=np.array([[.25, .25, 0.]]),
                   peak=np.array([[.25, .25, 0.]]), top=np.array([[7, 2, -1]]),
                   scale=np.ones((1, 3)), words=row["native"], label=np.array([-1]),
                   fresh=np.array([1]), gold=np.array([2]))
        for _, hit in assess(**row).values():
            self.assertTrue(hit[0])  # unseen beats known, 2 beats 7
        row.update(native=np.array([[.375, .375]]), words=np.array([[.375, .375]]),
                   rest=np.array([[.125, .125, 0.]]), peak=np.array([[.125, .125, 0.]]),
                   base=np.array([.375]), label=np.array([0]), fresh=np.array([-1]),
                   gold=np.array([8]))
        for _, hit in assess(**row).values():
            self.assertTrue(hit[0])  # ordinal 0 beats lower word ID
        row["words"][0] = [.375-2.**-45, .375+2.**-45]
        self.assertFalse(assess(**row)["contextual"][1][0])

    def test_zero_support_and_underflow(self):
        row = one()
        row.update(scale=np.zeros((1, 1)), words=np.array([[.5, .5]]), base=np.array([.5]),
                   gold=np.array([9]), label=np.array([-1]), fresh=np.array([0]),
                   probs=np.array([[0., .5, .5, 0.]]))
        for loss, hit in assess(**row).values():
            self.assertTrue(np.isposinf(loss[0]))
            self.assertFalse(hit[0])
        row.update(scale=np.array([[1e-120]]), probs=np.array([[1e-120, .5, .5, 0.]]),
                   base=np.array([1e-290]), gold=np.array([42]))
        for loss, _ in assess(**row).values():
            self.assertAlmostEqual(loss[0], 410*np.log(10.))

    def test_empty_vocabulary_part_and_future_ordinal(self):
        row = one()
        row.update(native=np.zeros((1, 0)), ids=np.zeros(0, np.int64), words=np.zeros((1, 0)),
                   rest=np.ones((1, 1)), peak=np.ones((1, 1)), scale=np.ones((1, 1)),
                   label=np.array([-1]), fresh=np.array([0]), base=np.array([1.]), gold=np.array([9]),
                   position=np.zeros((1, 0), np.int32), valid=np.zeros((1, 0), bool),
                   probs=np.ones((1, 1)))
        for loss, hit in assess(**row).values():
            self.assertAlmostEqual(loss[0], 0.)
            self.assertTrue(hit[0])
        row.update(ids=np.array([9]), native=np.zeros((1, 1)), words=np.zeros((1, 1)))
        self.assertTrue(assess(**row)["mix"][1][0])
        row.update(native=np.ones((1, 1)), words=np.ones((1, 1)), label=np.array([0]),
                   fresh=np.array([-1]), rest=np.zeros((1, 0)), peak=np.zeros((1, 0)),
                   scale=np.zeros((1, 0)), top=np.zeros((1, 0), np.int32))
        self.assertTrue(assess(**row)["mix"][1][0])

    def test_tolerance_and_bad_data(self):
        row = one()
        row["probs"] = row["probs"].astype(np.float32)
        row["probs"][0, 1] += 4.e-6
        row["base"][0] -= 4.e-6
        assess(**row)
        for key, value in (("probs", [[.25, .375, .37501, 0.]]),
                           ("probs", [[.25, .37, .375, .005]]), ("probs", [[1., -.1, .1, 0.]]),
                           ("position", [[9, 1, 0]]), ("position", [[1., 1., 0.]]),
                           ("valid", [[1, 1, 0]]), ("base", [.25001]), ("ids", [1, 1]),
                           ("native", [[.25, .4]]), ("native", [[np.nan, .25]]),
                           ("scale", [[-1.]]), ("scale", [[1.6]]), ("peak", [[.51]]),
                           ("top", [[-1]]), ("top", [[8]]), ("words", [[.125]]),
                           ("fresh", [0]), ("label", [-1]), ("label", [2]), ("gold", [8])):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                assess(**dict(one(), **{key: np.array(value)}))
        for y, a in ((9, .49), (10, .52), (10, .1), (8, .25)):
            with self.assertRaises(ValueError):
                assess(**dict(one(), label=np.array([-1]), fresh=np.array([0]),
                              gold=np.array([y]), base=np.array([a])))
