import unittest

import numpy as np

from suffix_verify.causal import History, continuations, marginal, trace
from suffix_verify.report import compare, decisions, estimates, resample


def slow(ids):
    """Enumerate all eligible prefix endings instead of using the postings."""
    matches = {}
    for end in range(4, len(ids)):
        for width in range(4, min(end, 16) + 1):
            if ids[end-width:end] == ids[-width:]:
                matches[end] = width
    shortlist = list(matches)[-4:]
    return tuple(ids[i] for i in shortlist if matches[i] == max(matches[j] for j in shortlist))


class TestHistory(unittest.TestCase):
    def test_random_prefixes_and_overlaps(self):
        ids = np.random.default_rng(37).integers(0, 2, size=160).tolist()
        self.assertEqual(trace(ids, 160), [slow(ids[:i]) for i in range(160)])
        # A repeated run can reuse the immediately previous token.
        self.assertEqual(trace([5] * 7, 3), [(), (5,), (5,)])

    def test_posting_limit_before_reranking(self):
        key = [1, 2, 3, 4]
        state = History()
        for context, token in [(9, 11), (5, 12), (6, 13), (7, 14), (8, 14)]:
            for item in [context, *key, token]:
                state.observe(item)
        for item in [9, *key]:
            state.observe(item)
        # The fifth-oldest candidate would have the longest agreement.
        self.assertEqual(state.predict(), (12, 13, 14, 14))

    def test_sixteen_id_cap_and_crop(self):
        key = list(range(20, 36))
        past = [8, *key, 90, 9, *key, 91, 8, *key]
        self.assertEqual(trace([*past, 100], 1), [(90, 91)])
        self.assertEqual(trace([*past[-16:], 100], 1), [()])

    def test_future_mutation_and_updated_key(self):
        doc = np.tile([1, 2, 3, 4, 5, 6], 72).tolist()
        votes = trace(doc)
        for cut in (0, 1, 31, 32, 107, 255):
            prefix = doc[:len(doc) - 256 + cut]
            changed = trace(prefix + [999] * (256 - cut))
            self.assertEqual(votes[:cut+1], changed[:cut+1])
        # The first target enters the posting table before a later repeat.
        self.assertEqual(trace([1, 2, 3, 4, 5, 1, 2, 3, 4, 7], 6)[-1], (5,))

    def test_duplicate_votes_and_target_alignment(self):
        row = np.arange(4096, dtype=np.int64) + 100
        for i, token in enumerate([8, 8, 9]):
            row[10*i+1:10*i+6] = [1, 2, 3, 4, token]
        row[-260:-255] = [1, 2, 3, 4, 8]
        active, prob = continuations(row[None])
        self.assertTrue(active[0, 0])
        self.assertEqual(prob[0, 0], 2/3)
        row[-256] = 7
        active, prob = continuations(row[None])
        self.assertTrue(active[0, 0])
        self.assertEqual(prob[0, 0], 0.0)


class TestMixture(unittest.TestCase):
    def test_probability_product_and_reset(self):
        # Direct two-expert probability update over one 256-token episode.
        rng = np.random.default_rng(33)
        p = rng.uniform(.25, .9, size=256)
        active = rng.random(256) < .75
        r = rng.choice([0., .25, .5, 1.], 256) * active
        q = np.where(active, (p+r)/2, p)
        expected = []
        a = b = .5
        for u, v in zip(p, q, strict=True):
            expected.append((a*u + b*v) / (a+b))
            a, b = a*u, b*v
        fixed, static, post = marginal(-np.log(p), active, r)
        np.testing.assert_allclose(np.exp(-fixed), q, atol=1e-14, rtol=0)
        np.testing.assert_allclose(np.exp(-static), (p+q)/2, atol=1e-14, rtol=0)
        np.testing.assert_allclose(np.exp(-post), expected, atol=1e-14, rtol=0)
        self.assertAlmostEqual(np.exp(-post.sum()), a+b, delta=1e-12*(a+b))
        again = marginal(-np.log([p, p]), np.stack([active, active]), np.stack([r, r]))[2]
        np.testing.assert_array_equal(again[1], post)

    def test_abstention_and_numerical_stability(self):
        p = np.full(256, 1000.)
        r = np.zeros(256)
        active = np.zeros(256, dtype=bool)
        for score in marginal(p, active, r):
            np.testing.assert_array_equal(score, p)
        r[0] = 1
        with self.assertRaises(ValueError):
            marginal(p, active, r)
        active[:2] = True
        fixed, _, post = marginal(p, active, r)
        self.assertAlmostEqual(post[0], np.log(4))
        self.assertAlmostEqual(post[1], fixed[1])

    def test_hit_and_block_contributions(self):
        y = np.full((236, 256), 3.0)
        old = dict(short=np.ones(236), native=np.ones(236))
        r = np.zeros_like(y)
        r[:, ::32] = 1
        caches = {4: (r.astype(bool), r), 16: (np.ones_like(r, dtype=bool), r)}
        e = estimates((None, y, y, old), caches)
        np.testing.assert_allclose(e["gain_correct"]*32, e["first"])
        np.testing.assert_allclose(e["gain_elsewhere"]*32/31, e["later"])
        self.assertTrue((e["extra"] < 0).all())


class TestAnalysis(unittest.TestCase):
    def test_document_strata_and_leave_out(self):
        draws = np.random.default_rng(42).integers(59, size=(4, 10000, 59))
        x = np.repeat([1., 0., -1., 0.], 59)
        r = resample(x, draws)
        self.assertEqual(r["ci95"], [0., 0.])
        self.assertEqual((r["positive"], r["negative"], r["ties"]), (59, 59, 118))
        self.assertEqual(r["omit_one_domain"]["math"], 1/3)
        x.fill(0)
        x[0] = 59
        r = resample(x, draws)
        self.assertEqual(r["mean"], .25)
        self.assertEqual(r["omit_one_document"], [0., 59/232])
        self.assertEqual(r["ci95"], [0., .75])

    def test_gate_signs_and_changed_report(self):
        data = {
            arm: {k: dict(ci95=[.1, .2]) for k in ("gain", "gain_equal", "iteration", "extra")}
            for arm in ("F1", "F2")
        }
        data["F1"]["gain_equal"]["ci95"][0] = 0.
        data["F2"]["iteration"]["ci95"][0] = -.1
        gap = {"posterior_16": {"ci95": [-.1, .05]}}
        flags = decisions(data, gap)
        self.assertEqual(flags["transfer"], dict(F1=False, F2=True))
        self.assertFalse(flags["common"] or flags["reader_gap"] or flags["iteration"]["F2"])
        with self.assertRaises(ValueError):
            compare(flags, dict(flags, common=True))
