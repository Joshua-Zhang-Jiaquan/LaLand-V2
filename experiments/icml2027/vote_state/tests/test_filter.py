"""Generated token streams and a direct probability-space comparison."""

from dataclasses import FrozenInstanceError
from math import exp, fsum, isfinite, log
from random import Random
import unittest

from calibrated_cache import Distribution, State as Calibrated
from vote_state.filter import PATHS, State


K = Distribution(0.375, ((2, 0.25), (5, 0.25), (9, 0.125)))
A = Distribution(0.75, ((2, 0.125), (9, 0.125)))
NATIVE = Distribution(1.0, ())
NAMES = ("keep", "return", "half", "pooled", "split", "switch", "safe")


def normalize(v):
    total = fsum(v)
    return [x / total for x in v]


def conditioned(prior, k, a):
    return prior * k / (prior * k + (1.0 - prior) * a)


class VoteFilter(unittest.TestCase):
    def test_causal_immutable_laws_and_duplicate_support(self):
        self.assertEqual(PATHS, NAMES)
        s = State()
        f = s.predict(K, A, 0, True)
        self.assertEqual(f, s.predict(K, A, 0, True))
        self.assertEqual(tuple(f.laws), NAMES)
        self.assertEqual(tuple(f.rates), NAMES)
        self.assertEqual(tuple(f.rates.values()), (1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5))
        self.assertIs(f.laws["keep"], K)
        self.assertIs(f.laws["return"], A)
        # Both a local and a distant vote support 2. Token 9 has only a local vote.
        expected = Distribution(0.5625, ((2, 0.1875), (5, 0.125), (9, 0.125)))
        for name in NAMES[2:]:
            self.assertEqual(f.laws[name], expected)
        miss = f.observe(0, 7.0)
        hit = f.observe(5, 7.0)
        self.assertNotEqual(miss[1], hit[1])
        self.assertEqual(tuple(miss[0]), PATHS)
        f.rates.clear()
        f.laws["keep"] = A
        self.assertEqual(f.observe(5, 7.0), hit)
        self.assertEqual(f, s.predict(K, A, 0, True))
        with self.assertRaises(FrozenInstanceError):
            s.step = 2
        with self.assertRaises(TypeError):
            s.predict(K, A, 0, True, y=5)

    def test_longest_ties_from_the_first_filter(self):
        # Opening [0,32). Only the remote 11 is a winner. Another 11 is local.
        row = ((44, 7, 8), (36, 11, 8), (20, 11, 8), (18, 9, 4))
        empty = ((), (), ())
        intact = Calibrated().predict(row, empty, 100)
        self.assertEqual(intact.histogram, ((7, 1 / 3), (11, 2 / 3)))
        share = (1.0 - intact.base) / 3
        returned = Distribution(intact.base + share, ((7, share), (11, share)))
        f = State().predict(intact.predictive, returned, intact.gate, True)
        self.assertAlmostEqual(dict(f.laws["half"].atoms)[11], 1.5 * share)
        losses, state = f.observe(11, 9.0)
        first_loss, first_state = intact.observe(11, 9.0)
        self.assertEqual(losses["keep"], first_loss)
        # A shorter distant occurrence does not open a vote when every tie is local.
        second = first_state.predict(((46, 7, 8), (19, 11, 4)), empty, 101)
        dormant = state.predict(second.predictive, second.predictive, second.gate, False)
        _, after = dormant.observe(11, 9.0)
        self.assertEqual(state.switch, after.switch)
        self.assertEqual(first_state.step, 1)
        self.assertEqual(after.step, 2)

    def test_gate_isolation_and_eligibility_clock(self):
        _, after = State().predict(K, A, 0, True).observe(5, log(16.0))
        p = conditioned(0.5, K.base / 16 + 0.25, A.base / 16)
        exact = after.predict(K, A, 0, True)
        short = after.predict(K, A, 1, True)
        self.assertAlmostEqual(exact.rates["split"], p)
        self.assertAlmostEqual(exact.rates["switch"], 1 / 32 + 15 / 16 * p)
        self.assertEqual(short.rates["switch"], 0.5)
        self.assertEqual(short.rates["split"], 0.5)
        self.assertAlmostEqual(short.rates["pooled"], p)
        self.assertEqual(after.safe, (0.0, 0.0, 0.0))
        _, next_state = exact.observe(5, log(16.0))
        self.assertNotEqual(next_state.safe, after.safe)
        for gate in (0, 1, None):
            endpoint = NATIVE if gate is None else K
            f = next_state.predict(endpoint, endpoint, gate, False)
            self.assertEqual(tuple(f.rates.values()), (1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5))
            self.assertEqual(tuple(f.laws.values()), (endpoint,) * 7)
            losses, still = f.observe(5, 6.0)
            self.assertEqual(len(set(losses.values())), 1)
            self.assertEqual(still.step, next_state.step + 1)
            self.assertEqual(
                still.predict(K, A, 0, True).rates, next_state.predict(K, A, 0, True).rates
            )
            for field in ("pooled", "split", "switch", "safe"):
                self.assertEqual(getattr(still, field), getattr(next_state, field))

    def test_dense_trajectory_with_two_gates_and_document_safe(self):
        rng = Random(97041)
        state = State()
        pooled = 0.5
        split, switch = [0.5, 0.5], [0.5, 0.5]
        meta = [1 / 3] * 3
        cumulative = dict.fromkeys(PATHS, 0.0)
        # The independent reference normalizes dense expert probabilities directly.
        for i in range(256):
            gate = None if i % 11 == 0 else rng.randrange(2)
            eligible = gate is not None and i % 7 != 0
            q = normalize([0.01 + rng.random() for _ in range(15)])
            local = [0.0] * 15
            remote = [0.0] * 15
            if gate is not None:
                # Several independent occurrences may vote for the same ID.
                for _ in range(4):
                    local[rng.randrange(12)] += 1 / 16
                if eligible:
                    for _ in range(4):
                        remote[rng.randrange(12)] += 1 / 8

            def dense(votes):
                return [(1.0 - fsum(votes)) * p + v for p, v in zip(q, votes)]

            def law(votes):
                return Distribution(
                    1.0 - fsum(votes), tuple((y, v) for y, v in enumerate(votes) if v)
                )

            together = [l + r for l, r in zip(local, remote)]
            keep, abstain = law(together), law(local)
            k, a = dense(together), dense(local)
            f = state.predict(keep, abstain, gate, eligible)
            if eligible:
                expert = [split[gate], switch[gate], 0.5]
                trust = fsum(w * x for w, x in zip(meta, expert))
                rates = (1.0, 0.0, 0.5, pooled, split[gate], switch[gate], trust)
            else:
                rates = (1.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5)
            expected = {}
            for name, r in zip(NAMES, rates):
                self.assertAlmostEqual(f.rates[name], r, delta=5e-14)
                probabilities = [r * pk + (1.0 - r) * pa for pk, pa in zip(k, a)]
                observed = f.laws[name]
                self.assertLessEqual(set(dict(observed.atoms)), set(dict(keep.atoms)))
                distribution = [exp(-observed.loss(y, -log(q[y]))) for y in range(15)]
                self.assertAlmostEqual(fsum(distribution), 1.0, delta=2e-14)
                for v, w in zip(probabilities, distribution):
                    self.assertAlmostEqual(v, w, delta=2e-14)
                expected[name] = probabilities

            y = rng.randrange(15)
            losses, state = f.observe(y, -log(q[y]))
            self.assertEqual(state.step, i + 1)
            for name in NAMES:
                self.assertAlmostEqual(losses[name], -log(expected[name][y]), delta=2e-13)
                cumulative[name] += losses[name]
            if eligible:
                pooled = conditioned(pooled, k[y], a[y])
                split[gate] = conditioned(split[gate], k[y], a[y])
                switch[gate] = 1 / 32 + 15 / 16 * conditioned(switch[gate], k[y], a[y])
                meta = normalize(
                    [w * expected[name][y] for w, name in zip(meta, ("split", "switch", "half"))]
                )
        # Uniform document-level mixture identities, including all ineligible losses.
        for name, experts in (
            ("safe", ("split", "switch", "half")),
            ("pooled", ("keep", "return")),
        ):
            best = min(cumulative[x] for x in experts)
            log_evidence = log(fsum(exp(best - cumulative[x]) for x in experts) / len(experts))
            self.assertAlmostEqual(cumulative[name], best - log_evidence, delta=4e-12)
        with self.assertRaises(ValueError):
            state.predict(NATIVE, NATIVE, None, False)
        self.assertEqual(State().predict(K, A, 1, True).rates["safe"], 0.5)

    def test_twelve_atoms_and_extreme_losses(self):
        d = Distribution(0.25, tuple((i, 1 / 16) for i in range(12)))
        f = State().predict(d, NATIVE, 1, True)
        self.assertEqual(len(f.laws["safe"].atoms), 12)
        losses, _ = f.observe(10, 2000.0)
        self.assertAlmostEqual(losses["safe"], log(32))
        self.assertEqual(losses["return"], 2000.0)
        only = Distribution(1 / 16, ((2, 15 / 16),))
        s = State()
        for step in range(255):
            # On a miss, subtracting either rounded NLL from 1e30 would erase all evidence.
            losses, s = s.predict(only, NATIVE, 0, True).observe(3, 1.0e30)
            self.assertTrue(all(map(isfinite, losses.values())))
            self.assertAlmostEqual(s.pooled[0], -(step + 1) * log(16), delta=3e-12)
        tiny = s.predict(only, NATIVE, 0, True)
        self.assertTrue(0.0 < tiny.rates["pooled"] < 1e-300)
        self.assertGreaterEqual(tiny.rates["switch"], 1 / 32)
        losses, s = tiny.observe(2, 2000.0)
        self.assertTrue(all(map(isfinite, losses.values())))
        self.assertAlmostEqual(losses["pooled"], 255 * log(16) - log(15 / 16), delta=3e-12)
        self.assertEqual(s.pooled[0], 0.0)
        self.assertLess(s.pooled[1], -1200.0)

    def test_invalid_inputs_fail_closed(self):
        for constructor in (
            dict(step=257),
            dict(step=True),
            dict(safe=(0.0, 0.0, -1.0)),
            dict(step=1, pooled=(0.0, float("nan"))),
        ):
            with self.assertRaises(ValueError):
                State(**constructor)
        for args in (
            (K, K, None, True),
            (K, A, 0, False),
            (K, A, False, True),
            (K, A, 2, True),
            (K, A, 0, 1),
            (object(), A, 0, True),
            (A, K, 0, True),
            (K, Distribution(0.75, ((3, 0.25),)), 1, True),
            (K, Distribution(0.75, ((9, 0.25),)), 1, True),
        ):
            with self.assertRaises(ValueError):
                State().predict(*args)
        f = State().predict(K, A, 0, True)
        for args in ((True, 1.0), (-1, 1.0), (1, -1.0), (1, float("inf")), (1, float("nan"))):
            with self.assertRaises(ValueError):
                f.observe(*args)


if __name__ == "__main__":
    unittest.main()
