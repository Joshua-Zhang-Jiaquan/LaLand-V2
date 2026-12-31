"""Generated CPU IDs only. The dense reference deliberately allocates full vectors."""

from hashlib import sha256
import math
from pathlib import Path
import unittest

import numpy as np

from dual_greedy import Emission, Loss, Projection, Session
from suffix_cache import engine


def empirical(prefix, size):
    r = np.zeros(size, dtype=np.float64)
    postings = []
    for j in range(len(prefix) - 1, 3, -1):
        if prefix[j - 4 : j] != prefix[-4:]:
            continue
        length = max(
            n for n in range(4, min(j, 16) + 1) if prefix[j - n : j] == prefix[-n:]
        )
        postings.append((length, prefix[j]))
        if len(postings) == 4:
            break
    if postings:
        best = max(t[0] for t in postings)
        for length, token in postings:
            if length == best:
                r[token] += 1
        r /= r.sum()
    return r


def dense(e, r, odds):
    x = e.logits.astype(np.float64)
    v = np.exp(x - np.max(x))
    v /= v.sum()
    cp = np.zeros_like(v)
    for token, ok, logit in zip(e.ids, e.valid, e.pointer, strict=True):
        if ok:
            cp[token] += math.exp(logit)
    if cp.sum() > 0:
        cp /= cp.sum()
    keep, copy = math.exp(e.log_keep), math.exp(e.log_copy)
    p = (keep * v + copy * cp) / (keep + copy)
    q = (r + p) / 2 if r.any() else p
    a = math.exp(-abs(odds))
    ratio = 1 / (1 + a) if odds >= 0 else a / (1 + a)
    result = np.stack([p, q, (p + q) / 2, (1 - ratio) * p + ratio * q])
    np.testing.assert_allclose(result.sum(axis=1), 1, rtol=0, atol=1e-13)
    return result


class Toy:
    """A deterministic logit producer. All inputs are already visible IDs."""

    vocab = 13

    def __init__(self):
        self.history = []
        self.calls = 0

    @property
    def position(self):
        return len(self.history)

    def append(self, token):
        self.history.append(token)

    def emit(self):
        self.calls += 1
        tail = self.history[-9:]
        v = np.arange(self.vocab)
        x = np.cos(2.12 * v + sum(tail) + 0.13 * self.position)
        if not tail:
            return Emission(x, (), (), (), 0, -math.inf)
        ids = (0, *tail, tail[-1])
        z = np.arange(1, len(ids), dtype=float)
        return Emission(
            x,
            ids,
            (False,) + (True,) * len(z),
            (0.0, *np.log(z / z.sum())),
            math.log(0.8),
            math.log(0.2),
        )


class Greedy(unittest.TestCase):
    def test_pinned_protocol(self):
        protocol = Path(__file__).resolve().parents[1] / "DESIGN.md"
        self.assertEqual(
            sha256(protocol.read_bytes()).hexdigest(),
            "f6753e60f5c45dbd42608d3e2f8b63f22cadcfec47fc74267801bcd80f035b46",
        )

    def test_all_ids_dense_oracle(self):
        # Repeated four-ID keys, a longer tie, duplicate source and destination IDs.
        e = Emission(
            np.linspace(0, 1, 11),
            (0, 0, 3, 0),
            (False, True, True, True),
            (-1e30, math.log(0.2), math.log(0.5), math.log(0.3)),
            math.log(0.6),
            math.log(0.4),
        )
        postings = ((50, 2, 4), (38, 0, 8), (24, 5, 8), (12, 5, 8))
        r = np.zeros(11)
        r[[0, 5]] = (1 / 3, 2 / 3)
        for odds in (-math.inf, -1e300, -15, 0, 35, 1e300, math.inf):
            sparse = Projection(e, 11, postings, odds)
            self.assertEqual(sparse.candidates, (0, 3, 5, 10))
            truth = dense(e, r, odds)
            got = np.array([sparse.scores(i) for i in range(11)]).T
            np.testing.assert_allclose(got, -np.log(truth), rtol=0, atol=1e-12)
            self.assertEqual(
                [sparse.greedy(rule) for rule in Loss._fields],
                truth.argmax(axis=1).tolist(),
            )

    def test_causal_rolling_dense(self):
        for rule in Loss._fields:
            prefix = ([3, 2, 1, 0, 4, 7] * 3)[:-1]
            source = Toy()
            session = Session(source, prefix, horizon=17, rule=rule)
            reference = Toy()
            reference.history.extend(prefix)
            odds = 0.0
            for j in range(49):
                r = empirical(reference.history[-17:], reference.vocab)
                prob = dense(reference.emit(), r, odds)
                wanted = int(prob[Loss._fields.index(rule)].argmax())
                y = [7, 3, 2, 1, 0, 4][j % 6] if j < 21 else wanted
                got = (
                    next(session.teacher_forced([y]))
                    if j < 21
                    else next(session.generate(1))
                )
                self.assertEqual(
                    (got.id, got.greedy, got.lexical), (y, wanted, bool(r.any()))
                )
                np.testing.assert_allclose(
                    got.nll, -np.log(prob[:, y]), atol=1e-10, rtol=0
                )
                self.assertAlmostEqual(got.prior_log_odds, odds, places=10)
                reference.append(y)
                odds += math.log(prob[1, y]) - math.log(prob[0, y])
            self.assertEqual(source.calls, 49)
            self.assertEqual(source.history, reference.history)

    def test_engine_episode_and_reset(self):
        ids = ([1, 2, 3, 4, 5] * 820)[:4096]
        s = Session(Toy(), ids[:-256])
        observed = list(s.teacher_forced(ids[-256:]))
        base, *extras = np.array([v.nll for v in observed]).T
        expected, gap = engine.score(base, ids[-256:], engine.collect(ids))
        np.testing.assert_allclose(extras, expected, atol=1e-10, rtol=0)
        self.assertLess(gap, 1e-10)
        self.assertGreater(observed[32].prior_log_odds, 0)
        self.assertGreater(observed[-1].prior_log_odds, 0)
        reset = next(s.generate(1))
        self.assertTrue(reset.lexical)
        self.assertEqual(reset.prior_log_odds, 0)

    def test_future_mutations_and_generated_feedback(self):
        prompt = [0, 1, 3, 1] * 10
        origin = list(Session(Toy(), prompt).generate(40))
        accepted = [x.id for x in origin]
        self.assertEqual(origin, list(Session(Toy(), prompt).teacher_forced(accepted)))
        mutated = [*accepted[:19], *[(t + 1) % 13 for t in accepted[19:]]]
        changed = list(Session(Toy(), prompt).teacher_forced(mutated))
        self.assertEqual(origin[:19], changed[:19])
        self.assertEqual(origin[19].greedy, changed[19].greedy)
        self.assertEqual(origin[19].prior_log_odds, changed[19].prior_log_odds)

    def test_ties_and_extreme_scores(self):
        no_copy = Emission(np.zeros(5), (0,), (False,), (0.0,), 0.0, -math.inf)
        p = Projection(no_copy, 5, ((15, 3, 4), (10, 2, 4)), 0)
        self.assertEqual(p.greedy("base"), 0)
        self.assertEqual(p.greedy(), 2)
        self.assertEqual(Projection(no_copy, 5, (), 0).greedy(), 0)
        x = np.array([1.0e20, 1.0e20, -1.0e20])
        extreme = Emission(x, (2,), (True,), (0.0,), -10000.0, 0.0)
        trial = Projection(extreme, 3, ((6, 1, 5),), -1000.0)
        self.assertEqual(trial.greedy(), 2)
        self.assertAlmostEqual(trial.scores(0).base, 10000 + math.log(2))
        self.assertTrue(np.isfinite(trial.scores(1)).all())

    def test_large_vector_and_rejections(self):
        x = np.linspace(-6, 6, 248070, dtype=np.float32)
        x.flags.writeable = False
        e = Emission(x, (), (), (), 0.0, -math.inf)
        p = Projection(e, len(x), (), 0.0)
        self.assertIs(p.x, x)
        self.assertEqual(p.greedy(), len(x) - 1)
        expected = 12 + math.log(np.exp(x.astype(float) - 6).sum())
        self.assertAlmostEqual(p.scores(0).base, expected, places=10)
        for args in (
            (np.zeros(2), (0,), (False,), (0.0,), math.log(0.5), math.log(0.5)),
            (np.zeros(2), (2,), (True,), (0.0,), math.log(0.5), math.log(0.5)),
            (np.zeros(2), (1,), (True,), (1.0,), math.log(0.5), math.log(0.5)),
            (np.array([np.nan, 1.0]), (), (), (), 0.0, -math.inf),
        ):
            with self.assertRaises(ValueError):
                Projection(Emission(*args), 2, (), 0)
        session = Session(Toy())
        for invalid in (-1, 13, True, 1.0, None):
            with self.assertRaises(ValueError):
                list(session.teacher_forced([invalid]))
        self.assertEqual(session.reader.calls, 0)


if __name__ == "__main__":
    unittest.main()
