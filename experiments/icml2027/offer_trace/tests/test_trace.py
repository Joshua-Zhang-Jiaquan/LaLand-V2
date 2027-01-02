"""Generated histories and full native distributions only."""

import unittest
from unittest.mock import patch

import numpy as np

from backoff_state import lookup
from context_copy import _winner, evaluate_with_counts
from context_copy.tests.test_capture import fixture, oracle, trace
from offer_trace import READERS, cross_history, evaluate
from suffix_cache.oracle import _scan


def dense(x, p):
    """Direct scans and dense count arrays. The generated vocabulary fits without eviction."""
    w = np.ones((2, 4)) / 4
    rates = np.array([0., 1/32, 1/2, 15/16])
    observed, expected = np.zeros((2, p.shape[1]))
    seen = set()
    loss, hits = [], []
    totals = dict(native_accesses=0, multi=0, eligible=0, with_history=0, max_offers=0)
    for i, native in enumerate(p):
        prefix = x[:len(x)-256+i]
        row = _scan(prefix)
        vote = np.zeros_like(native)
        if row:
            depth = max(k for _, _, k in row)
            for _, v, k in row:
                vote[v] += k == depth
            vote /= vote.sum()
        else:
            for part in lookup.scan(prefix):
                if part:
                    ids = [v for _, v in part]
                    vote = np.bincount(ids, minlength=len(native)) + len(set(ids)) * vote
                    vote /= vote.sum()
        gate = int(not row)
        rate = w[gate] @ rates if vote.any() else 0.
        offers = set(np.flatnonzero(vote))
        multi = len(offers) > 1
        totals["multi"] += int(multi)
        totals["with_history"] += int(multi and bool(seen & offers))
        totals["native_accesses"] += len(offers)
        totals["max_offers"] = max(totals["max_offers"], len(offers))
        masses = [rate * vote]
        for denom in (.5, .5 + expected):
            a = vote * np.sqrt(np.clip((.5 + observed) / denom, .25, 4))
            masses.append(rate * a / a.sum() if a.any() else a)
        probs = (1-rate) * native + np.stack(masses)
        np.testing.assert_allclose(probs.sum(1), 1., rtol=0., atol=1e-14)
        choices = probs.argmax(1)

        y = x[len(prefix)]
        hits.append(choices == y)
        loss.append(-np.log(probs[:, y]))
        totals["eligible"] += int(multi and y in offers)
        observed *= .5 ** (1/32)
        expected *= .5 ** (1/32)
        rounded = np.exp(np.log(native).astype(np.float32).astype(np.float64))
        for v in offers:
            observed[v] += v == y
            expected[v] += (1-rate) * rounded[v] + masses[0][v]
        seen.update(offers)
        if offers:
            w[gate] *= (1-rates) * native[y] + rates * vote[y]
            w[gate] /= w[gate].sum()
    return np.array(loss).T, np.array(hits).T, totals


class TestOfferTrace(unittest.TestCase):
    def test_reference_and_unchanged_original(self):
        full, p = fixture()
        for width in (4096, 16384):
            x = full[-width:]
            r = trace(x, p)
            nll, hit, counts = evaluate(x, r)
            a, b, old = evaluate_with_counts(x, r)
            np.testing.assert_array_equal(nll["original"], a)
            np.testing.assert_array_equal(hit["original"], b)
            self.assertEqual(old["ambiguous"], counts["ambiguous"]["original"])
            for k in ("exact", "short", "empty"):
                self.assertEqual(old[k], counts[k])
            ll, ok, totals = dense(x, p)
            self.assertEqual(set(nll), set(READERS))
            self.assertEqual(set(hit), set(READERS))
            for k in totals:
                self.assertEqual(counts[k], totals[k])
            for j, k in enumerate(READERS):
                self.assertEqual(nll[k].dtype, np.float64)
                self.assertEqual(hit[k].dtype, np.bool_)
                np.testing.assert_allclose(nll[k], ll[j], rtol=0., atol=5e-13)
                np.testing.assert_array_equal(hit[k], ok[j])
                self.assertEqual(counts["loss_changed"][k], np.count_nonzero(nll[k] != a))
                self.assertLessEqual(counts["loss_changed"][k], counts["eligible"])
                self.assertLessEqual(counts["top_changed"][k], counts["changed"][k])
                self.assertLessEqual(counts["changed"][k], counts["with_history"])
            self.assertGreater(counts["changed"]["expected"], 0)
            self.assertGreater(counts["eligible"], 0)

    def test_all_winners_precede_outcomes(self):
        x, p = fixture()
        r = trace(x, p)
        calls = []

        class Target(np.ndarray):
            def __getitem__(self, index):
                if isinstance(index, int) and len(calls) != 3*(index+1):
                    raise AssertionError("target read before all decisions")
                return super().__getitem__(index)

        def watch(*args):
            calls.append(True)
            return _winner(*args)

        with patch("offer_trace._winner", watch):
            evaluate(x, {**r, "target": r["target"].view(Target), "y": r["y"].view(Target)})
        self.assertEqual(len(calls), 768)

    def test_future_change_and_masked_cells(self):
        x, p = fixture()
        later = x.copy()
        later[-135:] = 31
        a, b = trace(x, p), trace(later, p)
        a["dictionary"][np.isneginf(a["dictionary"])] = np.nan
        self.assertNotEqual(len(a["words"]), len(b["words"]))
        l1, h1, _ = evaluate(x, a)
        l2, h2, _ = evaluate(later, b)
        for k in READERS:
            np.testing.assert_array_equal(l1[k][:121], l2[k][:121])
            np.testing.assert_array_equal(h1[k][:121], h2[k][:121])

    def test_near_tie_and_one_offer(self):
        x = np.zeros(4096, np.int32)
        p = np.tile([.05, .05 + 47/81, .9 - 47/81], (256, 1))
        _, _, c = evaluate(x, trace(x, p))
        self.assertEqual((c["multi"], c["native_accesses"], c["max_offers"]), (0, 256, 1))
        for k in READERS:
            self.assertGreater(c["ambiguous"][k], 0)
            self.assertEqual(c["changed"][k], 0)

    def test_no_imputation(self):
        x = np.zeros(4096, np.int32)
        p = np.tile([.15, .85], (256, 1))
        r = trace(x, p)
        for value in (np.nan, -np.inf, -1., -0.01):
            broken = r["dictionary"].copy()
            broken[0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate(x, {**r, "dictionary": broken})
        for k, value in (("fingerprint", "x"), ("nknown", r["nknown"]-1),
                         ("first", r["first"]+1), ("target", r["target"].astype(np.float32))):
            with self.subTest(key=k), self.assertRaises(ValueError):
                evaluate(x, {**r, k: value})

    def test_missing_unaccepted_offer(self):
        x = np.zeros(4096, np.int32)
        x[-256] = 2
        r = trace(x, np.tile([.2, .7, .1], (256, 1)))
        # The only offer is 0. Neither native top 1 nor target 2 can supply its score.
        r["dictionary"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid native score"):
            evaluate(x, r)

    def test_long_lookup_short_native(self):
        x, p = fixture()
        # A valid successor in the older history can be absent from all short native columns.
        x[100:105] = [1, 2, 3, 4, 30]
        x[-260:-256] = [1, 2, 3, 4]
        x[-256] = 2
        r = trace(x[-4096:], p)
        self.assertNotIn(30, r["words"])
        minimal = {k: r[k] for k in ("fingerprint", "y", "target")}
        actual = cross_history(x, minimal)
        self.assertEqual(actual.dtype, np.float64)
        expected, _ = oracle(x, p)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=5e-13)
        np.testing.assert_array_equal(actual, evaluate_with_counts(x, trace(x, p))[0])
        self.assertTrue(np.any(actual != evaluate_with_counts(x[-4096:], r)[0]))
        for bad in ({"fingerprint": trace(x, p)["fingerprint"]},
                    {"y": r["y"] + 1}, {"target": np.full(256, np.inf)}):
            with self.subTest(key=next(iter(bad))), self.assertRaises(ValueError):
                cross_history(x, {**minimal, **bad})
        with self.assertRaises(ValueError):
            cross_history(x[-4096:], r)
