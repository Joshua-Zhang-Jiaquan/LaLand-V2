"""Generated checks with a separate binary64 log-odds predictor."""

from decimal import localcontext
from math import exp, isfinite, log, log1p
from random import Random
import unittest

from vote_state.reference import PATHS, verify


def _nll(energies):
    minimum = min(energies)
    return minimum - log(sum(exp(minimum - x) for x in energies))


def _prob(odds):
    return exp(-max(0.0, -odds)) / (1.0 + exp(-abs(odds)))


def _trace(rows):
    """Input rows are gate, eligible, K and A. Fill the tail with neutral rows."""
    losses = {p: [] for p in PATHS}
    rates = {p: [] for p in PATHS}
    gates, eligible = [], []
    pooled = 0.0
    split = [0.0, 0.0]
    switch = [0.0, 0.0]
    meta = [0.0, 0.0, 0.0]
    for g, active, k, a in rows + [(None, False, 4.0, 4.0)] * (256 - len(rows)):
        gates.append(g)
        eligible.append(active)
        rr = [1.0, 0.0, 0.5]
        ll = [k, a]
        if active:
            odds = (pooled, split[g], switch[g])
            rr.extend(map(_prob, odds))
            for t in (0.0, *odds):
                z = log1p(exp(-abs(t)))
                ll.append(z + _nll((k + max(-t, 0.0), a + max(t, 0.0))))
            normalizer = _nll(meta)
            rr.append(sum(exp(normalizer - x) * r for x, r in zip(meta, (rr[4], rr[5], 0.5))))
            meta = [x + loss for x, loss in zip(meta, (ll[4], ll[5], ll[2]))]
            ll.append(_nll(meta) - normalizer)
            pooled += a - k
            split[g] += a - k
            p = 1 / 32 + (15 / 16) * _prob(switch[g] + a - k)
            switch[g] = log(p) - log1p(-p)
        else:
            rr.extend([0.5] * 4)
            ll.extend([k] * 5)
        for path, value, fraction in zip(PATHS, ll, rr, strict=True):
            losses[path].append(value)
            rates[path].append(fraction)
    return losses, rates, gates, eligible


class Verification(unittest.TestCase):
    def test_no_eligibility_empty_prefix_and_closed_gates(self):
        args = _trace([(0, False, 0.0, 0.0), (1, False, 800.0, 800.0)])
        result = verify(*args)
        self.assertEqual(result, dict.fromkeys((
            "rate_error", "loss_error", "pooled_excess", "split_excess",
            "meta_excess", "pair_excess"), 0.0))
        self.assertTrue(all(type(v) is float for v in result.values()))

    def test_gate_isolation_equal_likelihood_transition_and_reset(self):
        args = _trace([(0, True, 1.0, 1.0 + log(3)),
                       (0, False, 1.0, 1.0), (1, True, 2.0, 1.0),
                       (0, True, 2.0, 2.0), (0, True, 9.0, 8.0)])
        rates = args[1]
        self.assertEqual(rates["split"][2], 0.5)
        self.assertAlmostEqual(rates["pooled"][2], 0.75)
        self.assertAlmostEqual(rates["split"][4], 0.75)
        p = 1 / 32 + (15 / 16) * 0.75
        self.assertAlmostEqual(rates["switch"][3], p)
        self.assertAlmostEqual(rates["switch"][4], 1 / 32 + (15 / 16) * p)
        first = verify(*args)
        self.assertEqual(verify(*args), first)
        self.assertLess(first["rate_error"], 1e-14)
        self.assertLess(first["loss_error"], 1e-14)

    def test_all_prefix_maxima_independently(self):
        rng = Random(812)
        rows = []
        for j in range(256):
            g = rng.choice((None, 0, 1, 0, 1))
            eligible = g is not None and j % 7 != 0
            k = rng.random() * 10
            a = rng.random() * 10 if eligible else k
            rows.append((g, eligible, k, a))
        args = _trace(rows)
        with localcontext() as context:
            context.prec = 5
            result = verify(*args)
            self.assertEqual(context.prec, 5)
        self.assertTrue(all(isfinite(x) and x >= 0 for x in result.values()))
        self.assertLess(result["loss_error"], 1e-11)
        self.assertLess(result["rate_error"], 1e-11)
        # Enumerate four fixed gate-specific trajectories, scoring every prefix.
        best = {k: 0.0 for k in ("pooled_excess", "split_excess", "meta_excess", "pair_excess")}
        paths = dict.fromkeys(PATHS, 0.0)
        fixed = [0.0] * 4
        for i, (gate, _, k, a) in enumerate(rows):
            for p in PATHS:
                paths[p] += args[0][p][i]
            for mask in range(4):
                fixed[mask] += (k, a)[(mask >> (gate or 0)) & 1]
            gaps = (paths["pooled"] - min(paths["keep"], paths["return"]),
                    paths["split"] - min(fixed),
                    paths["safe"] - min(paths[q] for q in ("split", "switch", "half")),
                    paths["safe"] - min(fixed))
            for name, gap in zip(best, gaps, strict=True):
                best[name] = max(best[name], gap)
        for name in best:
            self.assertAlmostEqual(best[name], result[name], delta=1e-11)

    def test_near_sharp_bounds_on_two_active_gates(self):
        # Fixed keep wins all tokens. After the first eligible update on each
        # gate, switch pays nearly -log(31/32) per token and split dominates.
        args = _trace([(i % 2, True, 0.0, 60.0) for i in range(256)])
        maxima = verify(*args)
        self.assertAlmostEqual(maxima["pooled_excess"], log(2), delta=1e-12)
        self.assertAlmostEqual(maxima["split_excess"], log(4), delta=1e-12)
        # Relative likelihoods against split are 1, (31/32)^254 and 2^-254.
        penalty = log(3) - log1p((31 / 32) ** 254 + 2 ** -254)
        self.assertAlmostEqual(maxima["meta_excess"], penalty, delta=1e-12)
        self.assertAlmostEqual(maxima["pair_excess"], log(4) + penalty, delta=1e-12)

    def test_tiny_products_recover_after_reversal(self):
        # Endpoints underflow in ordinary probability space. After the reversal
        # both the global and first gate posteriors recover to exactly one half.
        args = _trace([(0, True, 1000., 2300.), (0, True, 2300., 1000.),
                       (0, True, 1., 1.), (1, True, 2000., 1000.)])
        self.assertEqual(args[1]["pooled"][1:3], [1.0, 0.5])
        result = verify(*args)
        self.assertAlmostEqual(result["pooled_excess"], log(2), delta=2e-12)
        self.assertLess(result["loss_error"], 2e-12)

    def test_reject_each_derived_loss_and_all_logged_rates(self):
        for path in PATHS:
            for data, step in ((0, 2), (1, 0), (1, 3)):
                with self.subTest(path=path, data=data, step=step):
                    args = _trace([(1, True, 2., 1.), (0, True, 1., 3.), (1, True, 2., 4.)])
                    seq = args[data][path]
                    seq[step] += -1e-8 if seq[step] >= 1 else 1e-8
                    with self.assertRaises(ValueError):
                        verify(*args)

    def test_reject_prefix_violation_even_if_terminal_total_recovers(self):
        args = _trace([(0, True, 1., 101.)] * 4)
        for j in range(4):
            args[0]["pooled"][j] += 1.4e-10 if j < 2 else -1.4e-10
        with self.assertRaisesRegex(ValueError, "pooled_excess bound after step 1"):
            verify(*args)

    def test_reject_bad_inputs(self):
        for path, replacement in (
            ((1, "split"), float("nan")), ((0, "switch"), float("inf")),
            ((0, "return"), -1e-14), ((1, "safe"), 1.000000001),
            ((1, "return"), False), ((0, "return"), 4.01),
            ((2,), True), ((2,), -1), ((2,), 2), ((3,), 1), ((3,), True),
        ):
            with self.subTest(path=path, replacement=replacement):
                target = args = _trace([])
                for field in path:
                    target = target[field]
                target[-1] = replacement
                with self.assertRaises(ValueError):
                    verify(*args)
        for i in range(4):
            args = _trace([])
            (args[i]["safe"] if i < 2 else args[i]).pop()
            with self.assertRaises(ValueError):
                verify(*args)
        args = _trace([])
        args[0]["other"] = args[0].pop("safe")
        with self.assertRaises(ValueError):
            verify(*args)


if __name__ == "__main__":
    unittest.main()
