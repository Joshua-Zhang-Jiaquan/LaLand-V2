"""Generated recipients and timing-free parent adapter checks only."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from alignment_repair import CUT, State, analysis as a, run
from short_reader_262.index import _rows


def anchor(first):
    x = np.zeros(CUT, dtype="<u4")
    x[9:15] = np.arange(first, first + 6)
    return x


def generated():
    base = np.full(256, 4.)
    observed = np.zeros(256, dtype=int)
    observed[32:36] = np.arange(2, 6)
    rows = [()] * 256
    rows[31] = ((9, 1, 4),)
    donor = [()] * 256
    donor[31] = ((9, 11, 4),)
    donor[33] = ((CUT+20, 9, 4),)
    return a.score(observed, base, (rows, donor), (anchor(1), anchor(11)))


def previous():
    level = dict(mean=4., ci95=[4., 4.], by_domain=dict(english=4., chinese=4.))
    return dict(results={slot: dict(levels=dict(keyed=level)) for slot in ("all", "first", "later")})


class AnalysisTest(TestCase):
    def test_anchor_at_end_of_block_and_independent_exchange(self):
        x, (yes, no), overlap, error = generated()
        self.assertEqual((yes["active"], yes["post_update"], yes["covered"]), (4, 3, 4))
        self.assertEqual((yes["wins_base"], yes["wins_uniform"]), (4, 3))
        self.assertEqual((no["active"], no["covered"], no["windows"], overlap), (1, 0, 1, 1))
        self.assertEqual(x[3, 32], x[1, 32])
        self.assertTrue(np.all(x[3, 33:36] < x[1, 33:36]))
        self.assertEqual(int((x[2] != x[0]).sum()), 1)
        self.assertLess(error, 1e-12)

    def test_current_and_future_mutation(self):
        # Tiny synthetic prefix. Use real newest-four lookups and direct scans.
        prefix = np.arange(80, dtype="<u4") + 31
        prefix[9:15] = np.arange(1, 7)
        prefix[-4:] = prefix[5:9]
        x = np.concatenate((prefix, np.arange(256, dtype="<u4") + 1000))
        x[81:86] = np.arange(2, 7)
        def forecasts(seq, n):
            rows = _rows(seq)
            out, state = [], State()
            opening = anchor(1)
            opening[:80] = prefix
            for i in range(n):
                f = state.predict(rows[i], opening)
                out.append(f)
                state = f.observe(seq[80+i], 5.)[1]
            return out
        old = forecasts(x, 7)
        self.assertEqual([len(f.votes) for f in old], [0, 3, 3, 3, 3, 0, 0])
        for i in range(6):
            mutated = x.copy()
            mutated[80+i:] += 500
            self.assertEqual(forecasts(mutated, i+1), old[:i+1])

    def test_counts_zero_support_and_parent_reconciliation(self):
        items = [generated()] * 40
        report = a.summarize(items, previous())
        for group, n in (("all", 40), ("chinese", 20), ("english", 20)):
            c = report["activity"][group]
            self.assertEqual(c["joint_active"], n)
            self.assertEqual(c["intact"]["active"], n * 4)
            self.assertEqual(c["intact"]["covered_pairs"], n // 2)
        self.assertTrue(report["criteria"]["all_three"])
        # An entirely inactive panel is a valid negative outcome.
        opening = anchor(1)
        empty = a.score((2,)*256, np.full(256, 4.), ([()]*256,)*2, (opening,)*2)
        zeros = a.summarize([empty]*40, previous())
        self.assertEqual(zeros["criteria"], dict(positive_lower=[], all_three=False))
        self.assertEqual(zeros["results"]["all"]["contrasts"]["uniform"]["tied"], 20)
        fake = previous()
        fake["results"]["all"]["levels"]["keyed"]["mean"] = 3.9
        with self.assertRaises(ValueError):
            a.summarize(items, fake)
        with self.assertRaises(ValueError):
            a.summarize(items[:-1], previous())

    def test_whole_pair_family_band(self):
        # Large opposing recipient effects cancel within each reciprocal pair.
        seed = generated()
        items = []
        for i in range(40):
            scores = np.full((4, 256), 4.)
            scores[3] -= .03 + .001*(i//2) + (-1)**i*.04
            scores[1] -= .002*(i//2)
            scores[2] -= .0015*(i//2)
            items.append((scores, *seed[1:]))
        stats = a.summarize(items, previous())["results"]["all"]
        x = np.stack([it[0] for it in items])[:, :, 0]
        means = (x[:, :3] - x[:, 3:]).reshape(20, 2, 3).mean(axis=1)
        rng = np.random.Generator(np.random.PCG64(42))
        draws = sum(means[j+rng.integers(10, size=(10000, 10))].mean(axis=1)
                    for j in (0, 10)) / 2
        radius = np.quantile(abs(draws-means.mean(axis=0)).max(axis=1), .95)
        self.assertAlmostEqual(stats["radius"], radius, places=12)
        for j, name in enumerate(a.CONTROLS):
            c = stats["contrasts"][name]
            np.testing.assert_allclose(c["ci95"], np.quantile(draws[:, j], (.025, .975)), atol=1e-12)
            self.assertAlmostEqual(c["mean"], means[:, j].mean(), places=12)
            self.assertEqual(c["better"], 20)

    def test_private_bindings_on_generated_objects(self):
        # Run every original scorer and both prefix oracles at a tiny test geometry.
        def stub_run(stage, x, y):
            return analysis.score(x, y, np.full(256, 4.), stage)
        scope = {11778: (4352, 128)}
        compact = run.binding.bind(run.parent.score, SCOPE=scope)
        fake = SimpleNamespace(index=run.parent.index, SCOPE=scope, NAMES=run.parent.NAMES,
                               aggregate=run.parent.aggregate, score=compact)
        x = np.arange(4352, dtype="<u4")
        y = x+100
        x[-260:-256] = x[5:9]
        expected = compact(x, y, np.full(256, 4.), 11778)
        captured = []
        with patch.dict(stub_run.__globals__, analysis=None), patch.object(run, "CUT", 128), \
                patch.object(run, "parent", fake), patch.object(run.replay, "run", stub_run):
            result = run.collect(captured)(stage=11778, x=x, y=y)
        np.testing.assert_array_equal(expected[0], result[0])
        self.assertEqual(expected[1:], result[1:])
        self.assertEqual(len(captured), 1)
        self.assertEqual(len(captured[0][-1][0]), 128)
        self.assertEqual(captured[0][2][0][0], ((9, 9, 4),))
        self.assertEqual(captured[0][2][1][0], ())
        np.testing.assert_array_equal(result[0][-1], captured[0][1])
        with self.assertRaises(ValueError):
            run.run(keyed="0"*64)
