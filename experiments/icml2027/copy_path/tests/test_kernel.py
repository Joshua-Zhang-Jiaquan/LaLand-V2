"""Exercise the online API, including overlapping keys, ties and sparse state."""

from math import exp, fsum, log
from random import Random
from unittest import TestCase
from unittest.mock import patch

from copy_path import State, Reader, ENTRY, SURVIVAL, LOG_TWO, restrict


class Predict(TestCase):
    def test_tied_tokens_keep_position_identity(self):
        inputs = ((32, 3, 5), (30, 3, 5), (9, 2, 4))
        f = State().predict(inputs, 40)
        self.assertEqual(len(f.parts), 2)
        self.assertEqual(f.inner.atoms, ((3, ENTRY),))
        _, s = f.observe(3, 50.0)
        self.assertEqual(len(s.active), 2)
        g = s.predict(((33, 10, 6), (28, 11, 6)), 41)
        w = dict(g.inner.atoms)
        self.assertAlmostEqual(w[10], SURVIVAL / 2)
        self.assertAlmostEqual(w[11], ENTRY / 2)

    def test_reassignment_and_no_hit(self):
        states = {}
        for mode in ("keyed", "scalar", "fixed"):
            _, s = State(mode).predict(((23, 7, 6),), 50).observe(7, 34.0)
            f = s.predict(((16, 8, 4),), 51)
            states[mode] = f.parts[0][-1]
            _, miss = f.observe(1, 10.0)
            self.assertEqual(miss.active, ())
            self.assertEqual(miss.predict(((17, 0, 6),), 52).parts[0][-1], ENTRY)
            blank = s.predict((), 51)
            self.assertEqual(blank.predictive.base, 1.0)
            _, next_state = blank.observe(1, 5.0)
            self.assertEqual(next_state.active, ())
            self.assertEqual(next_state.odds, s.odds)
        self.assertEqual(states["keyed"], ENTRY)
        self.assertEqual(states["fixed"], ENTRY)
        self.assertAlmostEqual(states["scalar"], SURVIVAL)

    def test_invalid_postings_and_cropping(self):
        for row in (((20, 1, 5),), ((6, 1, 7),), ((8, 2, 5), (8, 1, 4)), ((8, -1, 4),)):
            with self.assertRaises(ValueError):
                State().predict(row, 20)
        self.assertEqual(
            restrict(((22, 3, 12), (20, 7, 8), (18, 7, 6)), 16),
            ((22, 3, 6), (20, 7, 4)),
        )
        with self.assertRaises(ValueError):
            State(active=((17, 0.1),)).predict((), 18)

    def test_every_prefix_and_normalization(self):
        rng = Random(42)
        for mode in ("keyed", "fixed", "scalar"):
            s = State(mode)
            excess = earlier = 0.0
            for i in range(256):
                row = tuple(
                    (40 + i + 10 * j, rng.randrange(4), 6) for j in range(3, -1, -1)
                )
                q = s.predict(row, 128 + i)
                prob = fsum(exp(-q.predictive.loss(t, log(4))) for t in range(4))
                self.assertAlmostEqual(prob, 1)
                t = row[1][1] if i < 20 else rng.randrange(4)
                loss, s = q.observe(t, log(4))
                excess += loss - log(4)
                earlier += q.inner.loss(t, log(4)) - log(4)
                self.assertLessEqual(excess, LOG_TWO + 1e-11)
                self.assertAlmostEqual(
                    excess, LOG_TWO - log(1 + exp(-earlier)), places=10
                )
                self.assertLessEqual(len(s.active), 4)

    def test_extreme_surprise(self):
        f = State().predict(((99, 7, 9),), 100)
        value, s = f.observe(7, 2000.0)
        self.assertAlmostEqual(value, -log(ENTRY / 2))
        self.assertAlmostEqual(s.active[0][1], 1.0)
        loss, _ = s.predict(((100, 9, 9),), 101).observe(4, 2000.0)
        self.assertAlmostEqual(loss, 2000.0 + log(16.0))

    def test_online_order_overlap_and_discard(self):
        from suffix_cache.index import Index

        base = Reader([3] * 3840)
        with self.assertRaises(ValueError):
            base.observe(3, 1.0)
        k = 0
        get = Index.lookup

        def count(index):
            nonlocal k
            k += 1
            return get(index)

        with patch.object(Index, "lookup", count):
            for _ in range(256):
                one = base.predict()
                self.assertIs(base.predict(), one)
                self.assertAlmostEqual(one.loss(3, 1.0), base.observe(3, 1.0))
            self.assertEqual(k, 256)
            with self.assertRaises(ValueError):
                base.predict()

    def test_api_matches_separate_local_reader_and_future_edits(self):
        import numpy as np
        from suffix_cache import oracle
        from short_reader_262 import index
        from copy_path.reference import losses

        rng = np.random.default_rng(42)
        early = rng.integers(0, 12, size=8192, dtype=np.uint32)
        early[-260:-212] = early[900:948]
        early[-190:-137] = early[-790:-737]
        edited = early.copy()
        edited[-152:] = (edited[-152:] + 1) % 12
        score = np.full(256, log(12))
        local = oracle.audit(early[-4096:], score)[1][2]
        target = tuple(early[-256:].tolist())
        rows = index._rows(early)
        for mode in ("scalar", "keyed", "fixed"):
            online = Reader(early[:-256].tolist(), mode=mode)
            control = Reader(edited[:-256].tolist(), mode=mode)
            expected = losses(target, local.tolist(), rows, mode)
            for j, t in enumerate(target):
                f = online.predict()
                if j <= 104:
                    self.assertEqual(f, control.predict())
                self.assertAlmostEqual(
                    expected[j], online.observe(t, log(12)), places=10
                )
                control.predict()
                control.observe(int(edited[-256 + j]), log(12))
