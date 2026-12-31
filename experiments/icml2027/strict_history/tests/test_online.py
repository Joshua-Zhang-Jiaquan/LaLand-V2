"""Generated token streams, literal rescans and a sequence-probability reference."""

import math
import unittest

import numpy as np

import dual_history as dual
from strict_history import Reader, State, select
from suffix_cache.index import Index


def scan(history):
    """Rebuild four candidates from a visible list without the production index."""
    matches = []
    for p in range(len(history) - 1, 3, -1):
        if history[p - 4 : p] == history[-4:]:
            n = max(k for k in range(4, min(16, p) + 1) if history[p - k : p] == history[-k:])
            matches.append((p, history[p], n))
            if len(matches) == 4:
                break
    return tuple(matches)


def reference(history, start):
    whole = scan(history)
    recent = tuple((p + start, y, n) for p, y, n in scan(history[start:]))
    m = max((n for p, y, n in whole), default=0)
    admit = m >= 5 and all(n < m for p, y, n in recent)
    return whole, recent, whole if admit else recent, admit


def qloss(row, target, base):
    if not row:
        return base
    length = max(n for p, y, n in row)
    votes = [y for p, y, n in row if n == length]
    return -math.log((math.exp(-base) + votes.count(target) / len(votes)) / 2)


class Counted:
    """Instrument one reader instance without replacing the shared index class."""

    def __init__(self, index):
        self.index = index
        self.positions = []

    def lookup(self):
        self.positions.append(self.index.position)
        return self.index.lookup()

    def append(self, token):
        self.index.append(token)


class Online(unittest.TestCase):
    def test_threshold_clipping_and_ties(self):
        self.assertEqual(select((), 20), ((), False))
        self.assertEqual(select(((23, 8, 4),), 20), ((), False))
        self.assertEqual(select(((24, 8, 4),), 20), (((24, 8, 4),), False))
        far = ((19, 8, 5),)
        self.assertEqual(select(far, 20), (far, True))
        # A retained key owes its winning six-token extension to the old prefix.
        cross = ((41, 3, 5), (24, 9, 6))
        self.assertEqual(select(cross, 20), (cross, True))
        # The same extension cannot win against an equally strong buffered key.
        tie = ((48, 2, 6), (28, 1, 4), (24, 9, 6), (18, 4, 6))
        picked, admit = select(tie, 20)
        self.assertIs(admit, False)
        self.assertEqual(picked, ((48, 2, 6), (28, 1, 4), (24, 9, 4)))
        self.assertEqual(dual.crop(picked, 20), dual.crop(tie, 20))
        self.assertEqual(select(tie, 0), (tie, False))
        self.assertEqual(select(tie, 20), (picked, False))

    def test_independent_recent_index(self):
        rng = np.random.default_rng(42)
        for size in (1, 2, 4, 13):
            h = rng.integers(size, size=95).tolist()
            index = Index(len(h))
            for p, token in enumerate(h):
                if p >= 5:
                    row = index.lookup()
                    for start in (0, 1, p // 2, p - 4):
                        whole, recent, picked, admit = reference(h[:p], start)
                        self.assertEqual(row, whole)
                        self.assertEqual(select(row, start), (picked, admit))
                        if not admit:
                            self.assertEqual(recent, picked)
                index.append(token)

    def test_reject_malformed_order_and_integer_fields(self):
        for row in (
            ((14, 1, 5), (15, 2, 7)),
            ((14, 1, 5), (14, 2, 6)),
            ((5, 1, 6),),
            ((19, 2, 17),),
            ((9, 1, 3),),
            ((11, -1, 7),),
            ((8, 1, 5.0),),
            ((False, 1, 4),),
            ((12, 1),),
            ((22, 3, 5, 1),),
            [(5, 1, 4)],
            tuple((i, 0, 4) for i in range(8, 3, -1)),
        ):
            with self.assertRaises(ValueError):
                State().predict(row, 2)
        for start in (False, -1, 1.25):
            with self.assertRaises(ValueError):
                select((), start)

    def test_both_posteriors_update_after_rejection(self):
        # A strong remote hit separates the child odds, then a weak tie is removed.
        strong = State().predict(((16, 7, 9),), 20)
        self.assertTrue(strong.admits)
        state, _, _ = strong.observe(7, math.log(100))
        self.assertIs(type(state), State)
        self.assertEqual(state.buffered, 0.0)
        self.assertGreater(state.full, 3.0)
        for token in (2, 4):
            pred = state.predict(((45, 2, 5), (16, 4, 5)), 20)
            self.assertFalse(pred.admits)
            self.assertEqual(pred.components, (((2, 1.0),), ((2, 1.0),)))
            self.assertEqual(pred.prior, (state.buffered, state.full))
            after, d, s = pred.observe(token, math.log(10))
            delta = math.log(5.5) if token == 2 else -math.log(2)
            self.assertAlmostEqual(after.buffered, state.buffered + delta)
            self.assertAlmostEqual(after.full, state.full + delta)
            self.assertNotAlmostEqual(d, s)
            state = after
        abstain = state.predict(((19, 4, 4),), 20)
        self.assertFalse(abstain.admits)
        after, d, s = abstain.observe(4, 3.0)
        self.assertEqual(after, state)
        self.assertAlmostEqual(d, 3.0)
        self.assertAlmostEqual(s, 3.0)

    def test_sequential_predictions_and_one_bit_at_every_prefix(self):
        rng = np.random.default_rng(135)
        prefix = rng.integers(3, size=340).tolist()
        suffix = rng.integers(3, size=256).tolist()
        base = rng.uniform(0.1, 8.0, len(suffix))
        start = 304
        reader = Reader(prefix, start, len(suffix))
        reader.index = Counted(reader.index)
        q = []
        observed = []
        decisions = []
        for t, loss in enumerate(base):
            p = reader.predict()
            self.assertIs(p, reader.predict())
            visible = prefix + suffix[:t]
            _, narrow, picked, admit = reference(visible, start)
            decisions.append(admit)
            self.assertIs(p.admits, admit)
            ordinary = dual.State(*p.prior).predict(picked, start)
            self.assertEqual((p.dynamic, p.static), (ordinary.dynamic, ordinary.static))
            token = suffix[t]
            q.append([qloss(k, token, loss) for k in (narrow, picked)])
            observed.append(reader.observe(token, loss))
            self.assertIs(type(reader.state), State)
        self.assertTrue(any(decisions) and not all(decisions))
        self.assertEqual(
            reader.index.positions, list(range(len(prefix), len(prefix) + len(suffix)))
        )
        with self.assertRaises(ValueError):
            reader.predict()
        # Each child assigns half its sequence mass to the neural path. Average
        # the two resulting sequence probabilities and difference adjacent losses.
        bit = math.log(2)
        cum_p = np.cumsum(base)[:, None]
        cum_q = np.cumsum(q, axis=0)
        children = bit - np.logaddexp(-cum_p, -cum_q)
        per_token = np.diff(children, axis=0, prepend=0.0)
        static = bit - np.logaddexp(-per_token[:, 0], -per_token[:, 1])
        total = bit - np.logaddexp(-children[:, 0], -children[:, 1])
        dynamic = np.diff(total, prepend=0.0)
        np.testing.assert_allclose(observed, np.column_stack((dynamic, static)), rtol=0, atol=2e-12)
        actual = np.cumsum(np.asarray(observed)[:, 0])
        self.assertTrue(np.all(actual <= children.min(axis=1) + bit + 2e-11))
        np.testing.assert_allclose(
            [reader.state.buffered, reader.state.full], cum_p[-1] - cum_q[-1], rtol=0, atol=2e-11
        )

    def test_future_mutation_and_pending_state(self):
        def run(tokens):
            reader = Reader([1, 2, 3, 4, 5, 6] * 8, 41, len(tokens))
            with self.assertRaises(ValueError):
                reader.observe(7, 0.2)
            trace = []
            for token in tokens:
                p = reader.predict()
                trace.append(p)
                with self.assertRaises(ValueError):
                    reader.observe(token, math.nan)
                self.assertIs(p, reader.predict())
                reader.observe(token, 2.0)
            return trace

        first = run([1, 2, 3, 4, 5, 6, 7])
        second = run([1, 2, 3, 4, 5, 9, 1])
        self.assertEqual(first[:6], second[:6])
        self.assertNotEqual(first[6], second[6])

    def test_extreme_log_odds(self):
        p = State(1000.0, -1000.0).predict(((15, 3, 15),), 20)
        state, d, s = p.observe(3, 1300.0)
        self.assertAlmostEqual(d, 1300.0)
        self.assertAlmostEqual(s, 1000.0 + 2 * math.log(2))
        self.assertAlmostEqual(state.full, 300.0 - math.log(2))
        self.assertEqual(state.buffered, 1000.0)
