"""Synthetic tests for causal copy corrections. No model or corpus is needed."""

from dataclasses import FrozenInstanceError
from math import exp, fsum, inf, log, nan, sqrt
from random import Random
from unittest import TestCase

import calibrated_cache
from backoff_state import EMPTY
from offered_copy import CAPACITY, MAX_OFFERS, Entry, State


def exact(*words):
    return tuple((15 - i, word, 4) for i, word in enumerate(words))


def uniform(_):
    return log(1024.)


class OfferedTests(TestCase):
    def test_realizable_maximum_and_disjoint_paths(self):
        prefix = []
        for i in range(12):
            tail = ([5, 6, 7], [99, 6, 7], [99, 99, 7])[i // 4]
            prefix.extend([99, *tail, 30 + i])
        prefix.extend([98, 5, 6, 7])

        def row(k):
            return tuple((i, prefix[i]) for i in range(len(prefix) - 1, k - 1, -1)
                         if prefix[i-k:i] == prefix[-k:])[:4]

        self.assertEqual(row(4), ())
        group = tuple(map(row, (1, 2, 3)))
        s = State()
        p = s.predict((), group, len(prefix), uniform)
        self.assertEqual(MAX_OFFERS, 12)
        self.assertEqual(p.offers, tuple(range(30, 42)))
        self.assertEqual(s.predict(exact(1, 2, 3, 4), EMPTY, 16, uniform).offers, (1, 2, 3, 4))
        with self.assertRaises(ValueError):
            s.predict(exact(1), group, len(prefix), uniform)

    def test_deduplicate_and_never_query_a_rejected_posting(self):
        calls = []

        def native(i):
            calls.append(i)
            return uniform(i)

        rows = ((12, 6, 6), (10, 3, 6), (8, 4, 4), (6, 3, 6))
        p = State().predict(rows, EMPTY, 16, native)
        self.assertEqual(calls, [3, 6])
        losses, state = p.observe(3, uniform(3))
        self.assertEqual(calls, [3, 6])
        self.assertEqual(losses, (losses.original,) * 3)
        self.assertEqual([(e.word, e.observed) for e in state.entries], [(3, 1.), (6, 0.)])
        for e in state.entries:
            self.assertAlmostEqual(e.expected, exp(-p.original.loss(e.word, uniform(e.word))))
        # Shared history across lookup paths. The repeated offer gets one increment.
        p = state.predict((), (((10, 3), (9, 6)), ((10, 3),), ()), 17, native)
        self.assertEqual(calls, [3, 6, 3, 6])
        self.assertGreater(dict(p.counts.atoms)[3], dict(p.original.atoms)[3])
        _, after = p.observe(3, uniform(3))
        self.assertAlmostEqual(after.entries[0].observed, 1. + 2 ** (-1 / 32))
        self.assertEqual(len(after.entries), 2)

    def test_only_old_opportunities_change_the_current_forecast(self):
        high = [-log(x) for x in (0.55, 0.05, 0.4)]
        low = [high[1], high[0], high[2]]
        s = State()
        p = s.predict(exact(0, 1), EMPTY, 16, high.__getitem__)
        q = s.predict(exact(0, 1), EMPTY, 16, low.__getitem__)
        self.assertEqual(p.expected, q.expected)
        _, missed = p.observe(2, high[2])
        _, accepted = p.observe(0, high[0])
        _, swapped = q.observe(2, low[2])
        self.assertEqual(missed.control, swapped.control)
        self.assertEqual([e.word for e in missed.entries], [0, 1])
        self.assertEqual(s, State())
        self.assertEqual(p.original, p.expected)
        with self.assertRaises(FrozenInstanceError):
            p.position += 1
        a, b, c = [x.predict(exact(0, 1), EMPTY, 17, high.__getitem__)
                   for x in (missed, accepted, swapped)]
        self.assertEqual(a.counts, a.original)
        self.assertLess(dict(a.expected.atoms)[0], dict(a.original.atoms)[0])
        self.assertGreater(dict(c.expected.atoms)[0], dict(c.original.atoms)[0])
        self.assertGreater(dict(b.counts.atoms)[0], dict(b.original.atoms)[0])
        self.assertEqual(a.expected, missed.predict(exact(0, 1), EMPTY, 17, low.__getitem__).expected)
        losses, _ = a.observe(2, high[2])
        self.assertEqual(losses, (losses.original,) * 3)

    def test_decay_on_empty_steps_and_no_refresh_of_unoffered_hit(self):
        p = State().predict(exact(5), EMPTY, 16, uniform)
        _, s = p.observe(5, uniform(5))
        for i in range(32):
            p = s.predict((), EMPTY, 17 + i, self.fail)
            losses, s = p.observe(5, uniform(5))
            self.assertEqual(losses, (uniform(5),) * 3)
        self.assertEqual(s.entries[0].stamp, 1)
        observed, expected = s.entries[0].at(s.step)
        self.assertAlmostEqual(observed, .5)
        self.assertAlmostEqual(expected, .5 * s.entries[0].expected)
        p = s.predict(exact(5), EMPTY, 49, uniform)
        self.assertEqual(p.original, p.expected)
        _, after = p.observe(6, uniform(6))
        self.assertAlmostEqual(after.entries[0].observed, .5 * 2 ** (-1 / 32))

    def test_capacity_and_simultaneous_eviction(self):
        s = State()
        self.assertEqual(CAPACITY, 256)
        for step in range(64):
            row = exact(*range(4 * step, 4 * step + 4))
            _, s = s.predict(row, EMPTY, 16 + step, uniform).observe(4 * step, uniform(0))
        self.assertEqual([e.word for e in s.entries], list(range(256)))
        p = s.predict(exact(258, 257, 256, 0), EMPTY, 80, uniform)
        self.assertGreater(dict(p.counts.atoms)[0], dict(p.original.atoms)[0])
        _, s = p.observe(1, uniform(1))
        self.assertEqual([e.word for e in s.entries], [*range(4, 256), 0, 256, 257, 258])
        self.assertAlmostEqual(s.entries[-4].observed, .25)
        p = s.predict(exact(3, 2, 1, 259), EMPTY, 81, uniform)
        self.assertEqual(p.counts, p.original)
        self.assertEqual(p.expected, p.original)
        _, s = p.observe(2, uniform(2))
        self.assertEqual(len(s.entries), 256)
        self.assertEqual(s.entries[-3].observed, 1.)

    def test_invalid_inputs_and_native_score_roundoff(self):
        s = State()
        for bad in (nan, inf, -1., True, "1"):
            with self.assertRaises(ValueError):
                s.predict(exact(3), EMPTY, 16, lambda _: bad)
        with self.assertRaises(ValueError):
            s.predict(exact(3, 4), EMPTY, 16, lambda _: 0.)
        with self.assertRaises(ValueError):
            s.predict(((16, 3, 4),), EMPTY, 16, uniform)
        p = s.predict(exact(3), EMPTY, 16, lambda _: 2.)
        for word, nll in ((True, 2.), (248070, 2.), (4, nan), (4, 0.), (3, 2.000001)):
            with self.assertRaises(ValueError):
                p.observe(word, nll)
        _, plain = p.observe(3, 2.)
        _, rounded = p.observe(3, 2.0000001)
        self.assertEqual(plain.entries, rounded.entries)
        self.assertNotEqual(plain.control, rounded.control)
        for pos in (16, 18):
            with self.assertRaises(ValueError):
                plain.predict((), EMPTY, pos, uniform)
        for history in ((Entry(1, 2, 1., 0.),), plain.entries * 2):
            with self.assertRaises(ValueError):
                State(plain.control, plain.next_position, history)

    def test_extreme_tails_and_redrawn_evictions(self):
        # A direct timestamp sort after each step checks bounded retention.
        rng = Random(42)
        last = {}
        s = State()
        original = calibrated_cache.State()
        for step in range(256):
            words = rng.sample(range(480), 12)
            group = tuple(tuple((15 - j, words[4 * i + j]) for j in range(4))
                          for i in range(3))
            control = original.predict((), group, 16 + step)
            p = s.predict((), group, 16 + step, lambda _: 2000.)
            chosen = words[0] if step % 4 else 481
            losses, s = p.observe(chosen, 2000.)
            nll, original = control.observe(chosen, 2000.)
            self.assertEqual(losses.original, nll)
            self.assertEqual(s.control, original)
            self.assertLessEqual(max(losses) - min(losses), 2 * log(4.) + 1e-13)
            for word in words:
                last[word] = step + 1
            keep = sorted((stamp, word) for word, stamp in last.items())[-256:]
            self.assertEqual([(e.stamp, e.word) for e in s.entries], keep)
        with self.assertRaises(ValueError):
            s.predict((), EMPTY, 272, uniform)

    def test_dense_reference_for_frozen_256_step_control(self):
        rng = Random(42)
        vocab = range(21)
        s, original = State(), calibrated_cache.State()
        observed, expected = [0.] * len(vocab), [0.] * len(vocab)
        different = 0
        for step in range(256):
            position = 524032 + step
            weights = [rng.random() ** 3 + 1e-5 for i in vocab]
            probs = [w / fsum(weights) for w in weights]
            nll = [-log(x) for x in probs]
            row = exact(*rng.choices(vocab, k=4)) if step % 3 == 0 else ()
            group = EMPTY
            if step % 3 == 1:
                group = tuple(tuple((15 - j, rng.choice(vocab)) for j in range(4))
                              for _ in range(3))
            base = original.predict(row, group, position)
            p = s.predict(row, group, position, nll.__getitem__)
            self.assertEqual(p.original, base.predictive)
            sums = dict(base.atoms)
            offered = {i for i in vocab if sums.get(i, 0.) > 0}
            self.assertEqual(set(p.offers), offered)
            different += p.expected != p.counts

            # Independent dense allocation with eagerly decayed histories.
            q = [probs[i] * base.base + sums.get(i, 0.) for i in vocab]
            for prediction, account in ((p.counts, False), (p.expected, True)):
                self.assertEqual(prediction.base, base.base)
                self.assertEqual(set(dict(prediction.atoms)), set(sums))
                self.assertAlmostEqual(fsum(dict(prediction.atoms).values()), fsum(sums.values()))
                corrected = [exp(-prediction.loss(i, nll[i])) for i in vocab]
                self.assertAlmostEqual(fsum(corrected), 1., places=13)
                mult = [sqrt((.5 + observed[i]) / (.5 + account * expected[i])) for i in vocab]
                tilted = [sums.get(i, 0.) * min(2., max(.5, mult[i])) for i in vocab]
                for i in vocab:
                    if i not in offered:
                        self.assertEqual(prediction.loss(i, nll[i]), base.loss(i, nll[i]))
                        continue
                    want = probs[i] * base.base + tilted[i] / fsum(tilted) * fsum(sums.values())
                    self.assertAlmostEqual(corrected[i], want, places=13)
                    self.assertLessEqual(abs(log(corrected[i] / q[i])), log(4.) + 1e-13)

            y = rng.choice(p.offers) if p.offers and step % 2 else rng.choice(vocab)
            losses, s = p.observe(y, nll[y])
            loss, original = base.observe(y, nll[y])
            self.assertEqual(losses.original, loss)
            self.assertEqual(s.control, original)
            for i in vocab:
                observed[i] *= 2 ** (-1 / 32)
                expected[i] *= 2 ** (-1 / 32)
                if i in offered:
                    observed[i] += (i == y)
                    expected[i] += q[i]
            for e in s.entries:
                c, v = e.at(s.step)
                self.assertAlmostEqual(c, observed[e.word], places=13)
                self.assertAlmostEqual(v, expected[e.word], places=13)
        self.assertGreater(different, 100)
        with self.assertRaises(ValueError):
            s.predict((), EMPTY, 524288, uniform)
