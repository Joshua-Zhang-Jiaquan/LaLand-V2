"""Independent rational full-vocabulary mixtures on generated inputs only."""

from fractions import Fraction as F
from itertools import product
from math import exp2, fsum, isclose, isfinite, log, nextafter
from random import Random
from unittest import TestCase

import numpy as np

from mass_feedback.state import POLICIES, State


# Direct normalized word probabilities for a single fixed expert path.
# Multiplying the odds of one event multiplies every word in that event.
PRIOR = tuple(F(n, 16) for n in (1, 1, 2, 8, 2, 1, 1))


def law(native, groups, path, policy):
    if not path:
        return native
    first = 2 if policy == "novel" else 0
    odds = F(2)**(path[0]-3)
    values = [v * (odds if g == first else 1) for v, g in zip(native, groups)]
    if len(path) == 2:
        residual = [i for i, g in enumerate(groups) if g != 0]
        before = sum(values[i] for i in residual)
        for i in residual:
            if groups[i] == 2:
                values[i] *= F(2)**(path[1]-3)
        after = sum(values[i] for i in residual)
        if after:
            for i in residual:
                values[i] *= before/after
    return [v/sum(values) for v in values]


def groups_of(words, groups, rank):
    bins = [[i for i, g in enumerate(groups) if g == c] for c in range(3)]
    best = [min(b, key=lambda i: (-words[i], rank[i])) for b in bins]
    return ([float(sum(words[i] for i in b)) for b in bins],
            [float(words[i]) for i in best], [rank[i] for i in best])


def snapshot(state):
    return tuple(node.tobytes() for node in state._nodes)


class Base(TestCase):
    def same(self, a, b):
        self.assertEqual(a[0].tobytes(), b[0].tobytes())
        self.assertEqual(a[1].tobytes(), b[1].tobytes())
        self.assertEqual(a[2], b[2])


class Mixture(Base):
    def test_full_word_forecasts_and_sequential_expert_identity(self):
        # No factorized forecast is used by this oracle. Carry all 49 fixed
        # expert assignments under the exact accepted-word likelihoods.
        rng = Random(177313)
        rows = []
        for t in range(11):
            raw = rng.sample(range(1, 90), 9)
            native = [F(v, sum(raw)) for v in raw]
            groups = [(i+t) % 3 for i in range(9)]
            rows.append((native, groups, rng.sample(range(9), 9), (4*t+1) % 9))
        for policy in POLICIES:
            state = State(policy)
            count = {"original": 0, "listed": 1, "novel": 1, "static": 2, "tree": 2}[policy]
            paths = list(product(range(7), repeat=count))
            weights = [F(1) for _ in paths]
            for j, path in enumerate(paths):
                for k in path:
                    weights[j] *= PRIOR[k]
            self.assertEqual(sum(weights), 1)
            losses = []
            for native, groups, rank, target in rows:
                terms = [law(native, groups, path, policy) for path in paths]
                total = sum(weights)
                mixture = [sum(w*v for w, v in zip(weights, col))/total for col in zip(*terms)]
                self.assertEqual(sum(mixture), 1)
                mass, peak, order = groups_of(native, groups, rank)
                before = snapshot(state)
                new, top, choice = state.predict(mass, peak, order)
                self.assertEqual(before, snapshot(state))
                gold_mass, gold_peak, _ = groups_of(mixture, groups, rank)
                for observed, expected in ((new, gold_mass), (top, gold_peak)):
                    self.assertIs(observed.dtype.type, np.float64)
                    self.assertEqual(observed.shape, (3,))
                    np.testing.assert_allclose(observed, expected, rtol=3e-15, atol=0)
                self.assertIs(type(choice), int)
                best_word = min(range(9), key=lambda i: (-mixture[i], rank[i]))
                self.assertEqual(choice, groups[best_word])
                self.assertEqual(order[choice], rank[best_word])
                for i, g in enumerate(groups):
                    # Reconstruct every score solely by adding the log-mass change.
                    loss = -log(float(native[i])) + log(mass[g]) - log(new[g])
                    self.assertAlmostEqual(loss, -log(float(mixture[i])), places=13)
                    if i == target:
                        losses.append(loss)
                state.observe(groups[target])
                if policy == "static":
                    continue
                weights = [w*term[target] for w, term in zip(weights, terms)]
                evidence = sum(weights)
                self.assertAlmostEqual(fsum(losses), -log(float(evidence)), places=12)
                for path, w in zip(paths, weights):
                    prob = 1.
                    for node, k in zip(state._nodes, path, strict=True):
                        prob *= exp2(node[k])
                    self.assertTrue(isclose(prob, float(w/evidence), rel_tol=2e-14, abs_tol=0))

    def test_log_bounds_on_every_prefix_and_reset(self):
        self.assertEqual(POLICIES, ("original", "static", "listed", "novel", "tree"))
        for name, size in zip(POLICIES, (0, 0, 56, 56, 112), strict=True):
            for seed in (42, 91):
                s = State(name)
                self.assertEqual(s.state_bytes, size)
                rng = Random(seed)
                excess = []
                for t in range(256):
                    raw = [rng.randrange(1, 100) for _ in range(3)]
                    mass = [x/sum(raw) for x in raw]
                    peak = [x/(j+2) for j, x in enumerate(mass)]
                    new, top, _ = s.predict(mass, peak, [2, 1, 0])
                    self.assertAlmostEqual(fsum(new), 1., places=14)
                    self.assertEqual(s.state_bytes, size)
                    for a, b, c, d in zip(mass, peak, new, top):
                        self.assertAlmostEqual(log(a)-log(b), log(c)-log(d), places=13)
                    g = rng.randrange(3)
                    excess.append(log(mass[g])-log(new[g]))
                    s.observe(g)
                    if name != "static":
                        self.assertLessEqual(fsum(excess), size/56*log(2)+1e-11)

    def test_static_is_reset_tree_and_has_no_sequence_guarantee(self):
        inputs = ([.85, .09, .06], [.4, .09, .03], [1, 2, 0])
        static = State("static")
        reset = State("tree").predict(*inputs)
        excess = 0.
        for _ in range(256):
            observed = static.predict(*inputs)
            self.same(observed, reset)
            excess += log(.85)-log(observed[0][0])
            static.observe(0)
        self.assertGreater(excess, log(4))


class Edges(Base):
    def test_zero_groups_and_unvisited_nodes(self):
        state = State("tree")
        original = snapshot(state)
        for g in range(3):
            p = [float(j == g) for j in range(3)]
            result = state.predict(p, p, [0, 1, 2])
            self.same(result, (np.array(p), np.array(p), g))
            with self.assertRaises(ValueError):
                state.observe((g+1) % 3)
            state.observe(g)
            self.assertEqual(original, snapshot(state))
        state.predict([.35, .45, .20], [.2, .15, .05], [1, 2, 0])
        state.observe(0)
        after = snapshot(state)
        self.assertNotEqual(original[0], after[0])
        self.assertEqual(original[1], after[1])
        m, h, _ = state.predict([0, .6, .4], [0, .2, .1], [0, 1, 2])
        self.assertEqual((m[0], h[0]), (0, 0))
        state.observe(2)
        self.assertEqual(snapshot(state)[0], after[0])
        self.assertNotEqual(snapshot(state)[1], after[1])

    def test_causality_and_mutation(self):
        def run(name, targets):
            s = State(name)
            result = []
            for g in targets:
                m, h, pr = np.array([.4, .4, .2]), np.array([.2, .3, .1]), np.arange(3)
                p = s.predict(m, h, pr)
                result.append((p[0].copy(), p[1].copy(), p[2]))
                for v in (m, h, pr, p[0], p[1]):
                    v.fill(0)
                s.observe(g)
            return result

        for name in POLICIES:
            first = run(name, [1, 2, 1, 0, 1, 2])
            other = run(name, [1, 2, 1, 2, 2, 0])
            for x, y in zip(first[:4], other[:4]):
                self.same(x, y)
            if name in ("tree", "novel", "listed"):
                self.assertFalse(np.array_equal(first[4][0], other[4][0]))

    def test_original_signed_zero_and_floating_ties(self):
        mass = np.array([.25, .75, -0.])
        top = np.array([.2, .2, -0.])
        a, b, g = State("original").predict(mass, top, [8, 5, 2])
        self.assertEqual((a.tobytes(), b.tobytes(), g), (mass.tobytes(), top.tobytes(), 1))
        for policy in POLICIES:
            for left, right in ((0, 1), (1, 2), (0, 2)):
                p = [0., 0., 0.]
                p[left] = p[right] = .5
                h = [x/2 for x in p]
                order = np.array([2**64-1, 2**64-2, 2**64-3], np.uint64)
                self.assertEqual(State(policy).predict(p, h, order)[2], right)
                h[right] = nextafter(h[right], 0.)
                self.assertEqual(State(policy).predict(p, h, order)[2], left)

    def test_extreme_support_and_recoverable_log_tail(self):
        for policy in POLICIES:
            s = State(policy)
            for p in ([1., 1e-280, 1e-300], [1e-290, 1e-282, 1.],
                      [1., nextafter(0., 1.), nextafter(0., 1.)]):
                new, h, _ = s.predict(p, p, [0, 1, 2])
                self.assertTrue(np.isfinite(new).all() and (new > 0.).all())
                self.assertEqual(fsum(new), 1.)
                self.assertTrue(np.array_equal(new, h))
                s.observe(1)
        s = State("listed")
        excess = []
        for i in range(256):
            p, g = ([1.e-280, 1., 0.], 0) if i < 184 else ([1., 1.e-280, 0.], 1)
            new, _, _ = s.predict(p, p, [0, 1, 2])
            excess.append(log(p[g])-log(new[g]))
            self.assertLessEqual(fsum(excess), log(2)+1.e-10)
            s.observe(g)
            if i == 183:
                self.assertLess(s._nodes[0][0], -1074)
        # The first expert fell below FP64's linear range and later regained weight.
        z = s._nodes[0]
        self.assertTrue(all(map(isfinite, z)))
        self.assertGreater(exp2(z[0]), 0.)
        self.assertAlmostEqual(z[0]-z[-1], -6*(184-72), places=10)

    def test_protocol_and_probability_errors(self):
        with self.assertRaises(ValueError):
            State("full")
        s = State("tree")
        good = [.5, .5, 0.], [.4, .4, 0.], [0, 1, 2]
        with self.assertRaises(RuntimeError):
            s.observe(0)
        for i, bad in ((0, [.3, .4, 0]), (0, [1, -1, 1]), (1, [.5, .6, 0]),
                       (1, [.2, .4, .1]), (1, [.1, 0, 0]), (1, [float("nan"), .2, 0]),
                       (2, [[1, 2, 3]]), (2, [1., 2., 3.]), (0, [True, False, False])):
            args = list(good)
            args[i] = bad
            with self.assertRaises(ValueError):
                s.predict(*args)
        s.predict(*good)
        with self.assertRaises(RuntimeError):
            s.predict(*good)
        for bad in (None, True, 0., 2, 3, -1):
            with self.assertRaises(ValueError):
                s.observe(bad)
        s.observe(np.int32(1))
        with self.assertRaises(RuntimeError):
            s.observe(1)
