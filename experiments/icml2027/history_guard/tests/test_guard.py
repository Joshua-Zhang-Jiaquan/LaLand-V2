"""Synthetic prefixes and an exact rational sequence oracle."""

from fractions import Fraction as F
from math import exp, fsum, log
from random import Random
import unittest

from history_guard import ALTERNATIVE, BUFFER, CAP, Reader, _forecast, _update
from history_guard.bounds import gain


def best(history):
    """Rescan literal keys, including overlapping candidates, in reverse order."""
    matches = []
    for p in range(len(history) - 1, 3, -1):
        if history[p - 4 : p] == history[-4:]:
            n = 4
            while n < min(p, 16) and history[p - n - 1] == history[-n - 1]:
                n += 1
            matches.append((n, history[p]))
            if len(matches) == 4:
                break
    m = max((n for n, _ in matches), default=0)
    return m, [k for n, k in matches if n == m]


class Guard(unittest.TestCase):
    def test_sequence_probabilities_all_prefixes(self):
        rng = Random(42)
        history = [rng.randrange(4) for _ in range(310)]
        reader = Reader(history, 270, 256)
        neural = [F(i, 10) for i in (1, 2, 3, 4)]
        weights = [F(1), F(BUFFER), F(ALTERNATIVE), F(ALTERNATIVE)]
        products = [F(1)] * 4
        losses = []
        both = set()
        for _ in range(256):
            pred = reader.predict()
            b, near = best(history[270:])
            f, far = best(history)
            acting = f > 4 and f > b
            self.assertEqual(pred.admitted, acting)
            both.add(acting)
            terms = [[], near, far, far if acting else near]

            def likelihood(token):
                p = neural[token]
                return [
                    v * (p + F(t.count(token), len(t))) / 2 if t else v * p
                    for t, v in zip(terms, products, strict=True)
                ]

            def joint(paths):
                return sum(w * z for w, z in zip(weights, paths, strict=True)) / 2

            self.assertLessEqual(len(pred.extra), 4)
            mass = {k: exp(logp) for k, logp in pred.extra}
            for k in range(4):
                want = joint(likelihood(k)) / joint(products)
                actual = exp(pred.neural) * float(neural[k]) + mass.get(k, 0)
                self.assertAlmostEqual(actual, float(want), places=13)
            # Only now draw the target.
            token = rng.randrange(4)
            products = likelihood(token)
            losses.append(reader.observe(token, -log(float(neural[token]))))
            history.append(token)
            self.assertAlmostEqual(fsum(losses), -log(float(joint(products))), places=10)
            b_loss = -log(float((products[0] + products[1]) / 2))
            self.assertLessEqual(fsum(losses) - b_loss, CAP + 1e-11)
        self.assertEqual(both, {False, True})

    def test_exchange_admission_ties_and_tight_bound(self):
        # The local key predicts 6. A remote extension predicts 8, or 6 after exchange.
        suffix = [7, 1, 2, 3, 4, 6, 9, 1, 2, 3, 4]

        def build(prev, answer):
            return Reader([prev, 1, 2, 3, 4, answer] + suffix, 6, 1)

        remote, swapped, tie = build(9, 8), build(9, 6), build(0, 8)
        self.assertTrue(remote.predict().admitted)
        self.assertTrue(swapped.predict().admitted)
        self.assertFalse(tie.predict().admitted)
        clipped = Reader([9, 1, 2, 3, 4, 8] + suffix, 1, 1)
        self.assertTrue(clipped.predict().admitted)
        self.assertGreater(dict(remote.predict().extra)[8], dict(tie.predict().extra)[8])
        self.assertNotIn(8, dict(swapped.predict().extra))
        # As P(6) vanishes, buffered assigns 1/4 and the two other paths approach zero.
        self.assertAlmostEqual(remote.observe(6, 1000) - log(4), CAP, places=13)
        self.assertAlmostEqual(swapped.observe(6, 1000), log(4), places=13)

    def test_single_token_can_exceed_cap(self):
        r = Reader([9, 1, 2, 3, 4, 8, 7, 6, 7, 9, 1, 2, 3, 4], 9, 2)
        self.assertTrue(r.predict().admitted)
        first = r.observe(8, 1000.0)
        self.assertTrue(r.predict().admitted)
        second = r.observe(0, log(2))
        self.assertGreater(second - log(2), CAP)
        self.assertLess(first + second - 1000 - log(2), CAP)

    def test_rare_events_do_not_erase_votes_or_prior(self):
        # Adding either log prior to 1e20 rounds to the same binary64 value.
        self.assertEqual(1e20 + log(BUFFER), 1e20 + log(ALTERNATIVE))
        same = ((1, 1.0),)
        votes = (same, ((1, 0.5), (2, 0.5)), same)
        odds = tuple(_update(v, 1, 1e20) for v in votes)
        p = _forecast(odds, votes, False)
        # The full path assigned half as much mass to the rare realized token.
        expected = 0.25 * (ALTERNATIVE / 2) / (BUFFER + 1.5 * ALTERNATIVE)
        self.assertAlmostEqual(exp(dict(p.extra)[2]), expected, places=14)
        self.assertAlmostEqual(exp(p.neural) + fsum(exp(x) for _, x in p.extra), 1.0)

    def test_one_lookup_and_no_current_target(self):
        class Count:
            def __init__(self, index):
                self.index = index
                self.seen = []

            def lookup(self):
                self.seen.append(self.index.position)
                return self.index.lookup()

            def append(self, y):
                self.index.append(y)

        def run(labels):
            reader = Reader([1, 2, 3, 4, 5] * 6, 20, 4)
            reader.index = Count(reader.index)
            with self.assertRaises(ValueError):
                reader.observe(1, 0.5)
            predictions = []
            for token in labels:
                p = reader.predict()
                with self.assertRaises(ValueError):
                    reader.observe(token, float("nan"))
                self.assertIs(reader.predict(), p)
                predictions.append(p)
                reader.observe(token, 3.0)
            self.assertEqual(reader.index.seen, [30, 31, 32, 33])
            with self.assertRaises(ValueError):
                reader.predict()
            return predictions

        a, b = run([1, 2, 3, 4]), run([1, 2, 8, 9])
        self.assertEqual(a[:3], b[:3])
        self.assertNotEqual(a[3], b[3])

    def test_aggregate_bounds_and_sign(self):
        examples = [(-0.002, 0.001), (0.03, -0.001), (0.007, 0.004), (-0.002, -0.001)]

        def mean(items):
            return fsum(items) / len(examples)

        actual = [gain(x, y) for x, y in examples]
        self.assertGreaterEqual(mean(actual), gain(*(mean(v) for v in zip(*examples))))
        harm = mean(max(-z, 0) for z in actual)
        limit = -gain(*(mean(min(z, 0) for z in v) for v in zip(*examples)))
        self.assertLessEqual(harm, limit)
        for (x, y), z in zip(examples, actual):
            self.assertEqual(z < 0, exp(256 * x) + exp(256 * y) < 2)
