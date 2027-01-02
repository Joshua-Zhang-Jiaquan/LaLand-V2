"""Only synthetic short prefixes and fabricated scores enter the paired reducer."""

from inspect import signature
from math import log
from unittest import TestCase

import numpy as np

from backoff_state import analysis as a, run


def fixture(active=True):
    observations = tuple(i % 5 if active else 101+i for i in range(256))
    prefix = np.arange(192, dtype="<u4") % 7
    opening = np.arange(72, dtype="<u4") % 5
    prefix[:72] = opening
    prefix[72:] += 15
    prefix[-3:] = [2, 3, 4] if active else [500, 501, 502]
    output = []
    for closed in (47, 46):
        gates = [()]*256
        gates[10:10+closed] = [((12, 1, 4),)] * closed
        output.append(a.score(prefix, opening+31, observations, np.full(256, 4.), gates, cut=72))
    previous = dict(bootstrap=dict(clusters=20, per_language=10, draws=10000, seed=42),
                    numpy=np.__version__, activity={}, results={})
    for domain, count in (("all", 1850), ("english", 930), ("chinese", 920)):
        previous["activity"][domain] = dict(match=count)
    for slot in ("all", "first", "later"):
        level = dict(mean=4., ci95=[4., 4.], by_domain=dict(english=4., chinese=4.))
        previous["results"][slot] = dict(levels=dict(keyed=level))
    return [output[0]]*10 + [output[1]]*30, previous


class Paired(TestCase):
    def test_paired_draws_and_support(self):
        items, old = fixture()
        x = a.summarize(items, old)
        self.assertEqual(x["activity"]["all"]["eligible"], 8390)
        self.assertGreater(x["activity"]["all"]["views"]["intact"]["remote"], 0)
        self.assertEqual(x["activity"]["all"]["views"]["buffer"]["remote"], 0)
        self.assertLess(x["max_error"], 2e-10)
        for policy in ("backoff", "buffer", "exchange"):
            self.assertLessEqual(x["regret"][policy]["worst_prefix"], log(2)+2e-10)
        scores = np.stack([r[0] for r in items])
        delta = (scores[:, :-1]-scores[:, -1:]).mean(axis=2).reshape(20, 2, 4).mean(axis=1)
        rng = np.random.Generator(np.random.PCG64(42))
        draws = sum(delta[k+rng.integers(10, size=(10000, 10))].mean(axis=1)
                    for k in (0, 10)) / 2
        radius = np.quantile(abs(draws-delta.mean(axis=0)).max(axis=1), .95)
        all_rows = x["results"]["all"]
        self.assertAlmostEqual(all_rows["radius"], radius, places=12)
        for i, name in enumerate(a.CONTROLS):
            row = all_rows["contrasts"][name]
            np.testing.assert_allclose(row["ci95"], np.quantile(draws[:, i], [.025, .975]), atol=1e-12)
            arr = np.sort(delta[:, i])
            removed = min(3, int((arr < -1e-12).sum()))
            self.assertEqual(row["losses_removed"], removed)
            self.assertAlmostEqual(row["without_worst"], arr[removed:].mean(), places=12)
            desc = x["activity"]["all"]["effects"][name]
            self.assertAlmostEqual(desc["positive"]+desc["negative"], row["mean"])
            if name in ("buffer", "exchange"):
                self.assertAlmostEqual(desc["changed_gain"]+desc["unchanged_gain"], row["mean"])
        with self.assertRaises(ValueError):
            a.summarize(items[:-1], old)
        old["results"]["later"]["levels"]["keyed"]["mean"] += .1
        with self.assertRaises(ValueError):
            a.summarize(items, old)

    def test_no_available_votes_and_no_reset(self):
        items, old = fixture(False)
        x = a.summarize(items, old)
        self.assertEqual(x["criteria"], dict(positive_lower=[], joint=False))
        self.assertEqual(x["activity"]["all"]["views"]["intact"]["active"], 0)
        self.assertEqual(x["regret"]["backoff"]["worst_prefix"], 0.)

    def test_no_paths_opened_on_invalid_pin(self):
        signature(run.collect([], [])).bind(stage=11778, pilot=None, private=None, first=None,
                                            second=None, expected=None, receipt=None, source=None)
        with self.assertRaises(ValueError):
            run.run(keyed="0"*64)
