"""Synthetic traces only. The oracle sees the original full vocabulary."""

import unittest
from hashlib import sha256

import numpy as np

from backoff_state import lookup
from calibrated_cache.reference import products
from context_copy import evaluate, evaluate_with_counts
from suffix_cache.oracle import _scan


def trace(x, p):
    """Construct a compressed native record, including masked future columns."""
    cuts = np.arange(len(x) - 256, len(x))
    first = np.sort(np.unique(x[:-1], return_index=True)[1])
    words = x[first]
    lp = np.log(p)
    known = np.searchsorted(first, cuts)
    table = lp[:, words].astype(np.float32)
    table[np.arange(len(words)) >= known[:, None]] = -np.inf
    return dict(first=first, words=words, y=x[-256:].copy(), pred=p.argmax(1),
                nknown=known, high=lp.max(1), dictionary=table,
                target=lp[np.arange(256), x[-256:]],
                fingerprint=sha256(x.astype("<u4").tobytes()).hexdigest())


def fixture():
    rng = np.random.default_rng(408)
    x = rng.integers(0, 17, size=16384, dtype=np.int32)
    x[-256:-216] = x[700:740]
    x[-185:-153] = x[-590:-558]
    x[-122:-111] = np.arange(17, 28)
    x[-1] = 28
    p = rng.dirichlet(np.ones(32), 256)
    return x, p


def oracle(x, p):
    """Scan visible ID slices and compute all adjusted probabilities directly."""
    rows, groups, hits = [], [], []
    weights = np.ones((2, 4))
    rates = np.array([0, 1 / 32, .5, 15 / 16])[:, None]
    for i, native in enumerate(p):
        prefix = x[:len(x) - 256 + i]
        y = x[len(prefix)]
        row = _scan(prefix)
        rows.append(row)
        short = ((), (), ()) if row else lookup.scan(prefix)
        groups.append(short)
        voted = np.zeros_like(native)
        if row:
            length = max(item[2] for item in row)
            for _, t, match in row:
                if match == length:
                    voted[t] += 1.
            voted /= voted.sum()
        else:
            for small in short:
                if small:
                    ids = [t for _, t in small]
                    frequency = np.bincount(ids, minlength=len(native))
                    voted = frequency + len(set(ids)) * voted
                    voted /= voted.sum()
        if voted.any():
            w = weights[int(not row)]
            experts = rates * voted + (1 - rates) * native
            pred = w @ experts
            w *= experts[:, y]
            w /= w.sum()
        else:
            pred = native
        hits.append(pred.argmax() == y)
    base = -np.log(p[np.arange(256), x[-256:]])
    nll = products(x[-256:].tolist(), base.tolist(), rows, groups)
    return [v[0] for v in nll], hits


class Adapter(unittest.TestCase):
    def test_full_distribution_and_high_precision_losses(self):
        x, p = fixture()
        for length in (4096, 16384):
            ids = x[-length:]
            actual, hit, count = evaluate_with_counts(ids, trace(ids, p))
            nll, expected = oracle(ids, p)
            self.assertEqual((actual.dtype, hit.dtype), (np.float64, np.bool_))
            np.testing.assert_allclose(actual, nll, atol=5e-13, rtol=0.)
            np.testing.assert_array_equal(hit, expected)
            self.assertEqual(count["ambiguous"], 0)
            self.assertEqual(sum(count.values()), 256)
            self.assertTrue(min(count["exact"], count["short"], count["empty"]) > 0)

    def test_lookup_only_crop(self):
        x = np.full(16384, 9, dtype=np.uint32)
        x[67:72], x[-260:-255] = range(5), range(5)
        p = np.full((256, 10), .8 / 9)
        p[:, 5] = .2
        r = trace(x, p)
        full = evaluate(x, r)
        crop = evaluate(x, r, history=4096)
        local = evaluate(x[-4096:], trace(x[-4096:], p))
        self.assertLess(full[0][0], crop[0][0])
        self.assertTrue(full[1][0])
        self.assertFalse(crop[1][0])
        for a, b in zip(crop, local, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_empty_keeps_native_tie_and_ignores_masked_cells(self):
        x = np.zeros(4096, dtype=np.int64)
        x[-257:] = np.arange(1, 258)
        p = np.full((256, 258), .5 / 256)
        p[:, 1:3] = .25
        r = trace(x, p)
        r["pred"][:] = 2
        r["dictionary"][np.isneginf(r["dictionary"])] = np.nan
        nll, hit, count = evaluate_with_counts(x, r)
        self.assertEqual(count["empty"], 256)
        np.testing.assert_array_equal(nll, -r["target"])
        np.testing.assert_array_equal(hit, x[-256:] == 2)

    def test_changed_future_with_different_dictionary(self):
        x, p = fixture()
        z = x.copy()
        z[-135:] = 31
        a, b = trace(x, p), trace(z, p)
        self.assertNotEqual(len(a["words"]), len(b["words"]))
        for original, changed in zip(evaluate(x, a), evaluate(z, b), strict=True):
            np.testing.assert_array_equal(original[:121], changed[:121])

    def test_ties_and_rounding_bound(self):
        x = np.zeros(4096, dtype=np.int32)
        p = np.zeros((256, 3))
        p[:, 0] = .05
        p[:, 1] = .05 + 47 / 81  # Near tie after a unit copy forecast.
        p[:, 2] = 1 - p[:, 0] - p[:, 1]
        _, _, count = evaluate_with_counts(x, trace(x, p))
        self.assertGreaterEqual(count["ambiguous"], 1)
        prefix = x[:-256]
        prefix[:] = 9
        prefix[-33:-27] = (7, 3, 4, 5, 6, 0)
        prefix[-18:-12] = (8, 3, 4, 5, 6, 1)
        prefix[-4:] = (3, 4, 5, 6)
        p = np.full((256, 10), .6 / 7)
        p[:, :3] = (.1, .1, .2)
        self.assertTrue(evaluate(x, trace(x, p))[1][0])  # Older, lower-ID atom.

    def test_identity_and_native_alignment(self):
        x, p = fixture()
        r = trace(x, p)
        variants = {"fingerprint": "0" * 64, "first": r["first"] + 1,
                    "words": r["words"][::-1], "nknown": r["nknown"] + 1,
                    "y": r["y"] + 1, "high": np.zeros(256),
                    "dictionary": r["dictionary"].astype(np.float64),
                    "target": np.full(256, np.nan), "pred": np.full(256, -1)}
        for key, value in variants.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluate(x, dict(r, **{key: value}))
        with self.assertRaises(ValueError):
            evaluate(x[-4096:], r, history=16384)
        with self.assertRaises(ValueError):
            evaluate(x[:-1], r)
        with self.assertRaises(ValueError):
            evaluate(x.astype(float), r)


if __name__ == "__main__":
    unittest.main()
