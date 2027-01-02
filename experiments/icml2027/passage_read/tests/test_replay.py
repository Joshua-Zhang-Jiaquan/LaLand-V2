"""Causal edge cases and whole generated episodes in both layouts."""
from copy import deepcopy
from math import exp, fsum, log
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from backoff_state import EMPTY
from calibrated_cache import Distribution, State as Reader
from vote_state.observe import trajectory
from passage_read import header, mix, observe, report, run, verify


def episode(start=16128, cut=12288):
    opened = np.arange(cut, dtype=np.uint32) % 64
    y = tuple([5, 6, 42, 3, 7, 4, 2, 5] * 32)
    a = (start - 7, 5, 6)
    both = (a, (8198, 6, 6), (4101, 5, 6), (69, 5, 6))
    cases = ((both, EMPTY), ((), (((cut + 4, 2), (8198, 6)), ((4101, 5),), ((7, 7),))),
             ((), EMPTY), (((8196, 4, 6), (4101, 5, 9)), EMPTY))
    rows, groups = zip(*(cases[i % 4] for i in range(256)), strict=True)
    baseline, known, reader = np.full(256, log(64.)), [], Reader()
    for i, target in enumerate(y):
        score, reader = reader.predict(rows[i], groups[i], start + i).observe(target, float(baseline[i]))
        known.append(score)
    return opened, start, y, baseline, rows, groups, known


class Mixtures(TestCase):
    def test_full_probability_and_loss(self):
        state = mix.State()
        support = ((0, .2), (2, .55), (3, .25))
        base = Distribution(.6, ((0, .1), (1, .3)))
        true = np.array([.25, .45, .15, .15])
        h = np.array([.2, 0., .55, .25])
        weights = np.ones(4)
        for y in (1, 3, 0, 2, 1, 0, 0, 2):
            g = state.predict(base, support)
            r = np.average(mix.RATES, weights=weights)
            self.assertAlmostEqual(exp(g.log_value), r)
            self.assertAlmostEqual(exp(g.log_base), 1. - r)
            loss, mass, state = g.observe(y, log(4.))
            self.assertEqual(mass, h[y])
            self.assertAlmostEqual(exp(-loss), (1. - r) * true[y] + r * h[y])
            weights *= [(1. - v) * true[y] + v * h[y] for v in mix.RATES]

    def test_no_hit_and_extreme_log_mass(self):
        base = Distribution(1., ())
        s = mix.State()
        loss, mass, t = s.predict(base, ()).observe(2, 1000.)
        self.assertEqual((loss, mass, t.logs), (1000., None, s.logs))
        f = s.predict(base, ((1, 1.),))
        a, zero, failed = f.observe(2, 1000.)
        self.assertGreater(a, 1000.)
        self.assertEqual(zero, 0.)
        self.assertLess(failed.logs[-1], 0.)
        b, one, _ = f.observe(1, 1000.)
        self.assertAlmostEqual(b, -log(fsum(mix.RATES) / 4))
        self.assertEqual(one, 1.)

    def test_invalid_state_and_law(self):
        base = Distribution(1., ())
        with self.assertRaises(ValueError):
            mix.State(step=256).predict(base, ())
        with self.assertRaises(ValueError):
            mix.State((0., 0., -1., 0.))
        for atoms in (((7, .9),), ((1, .5), (1, .5)), ((2, .7), (0, .3)),
                      ((-1, 1.),), ((2, float("nan")),)):
            with self.assertRaises(ValueError):
                mix.State().predict(base, atoms)


class Replay(TestCase):
    def test_full_episodes(self):
        for start, cut in ((16128, 12288), (524032, 258048)):
            args = episode(start, cut)
            opening, _, words, native, rows, groups, _ = args
            old = trajectory(*args)
            view = (opening, rows, groups, old["losses"])
            tail = np.arange(144, dtype=np.int32) % 64
            result = observe.replay(tail, start, words, native, view, view)
            self.assertEqual(result["work"]["retrieved"], 256)
            self.assertEqual(result["work"]["changed"], 0)
            self.assertEqual(len(set(result["losses"].values())), 1)
            self.assertEqual(result["work"]["index_bytes"], 248070 * 10 + 2 * cut)
            self.assertLessEqual(max(result["checks"].values()), 1.e-9)
            total = fsum(v["gain"] for v in result["parts"].values())
            self.assertAlmostEqual(total, fsum(view[3]["safe"]) - result["losses"]["read"] * 256)

    def test_delayed_query_and_original_alignment(self):
        ids = np.arange(400, dtype=np.uint32)
        opening = np.full(12288, 500, dtype=np.uint32)
        rows, groups, base = ((),) * 256, (EMPTY,) * 256, np.full(256, log(512.))
        view = (opening, rows, groups, dict(keep=base, safe=base))
        got = []
        original = observe._checked

        def record(index, oracle, q, **kwargs):
            got.append(q.copy())
            return original(index, oracle, q, **kwargs)

        with patch.object(observe, "_checked", record):
            result = observe.replay(ids[:144], 16128, ids[144:], base, view, view)
        self.assertEqual(len(got), 3 * 256)
        for pos, query in enumerate(got):
            np.testing.assert_array_equal(query, ids[pos // 3:pos // 3 + 128])
        self.assertEqual(result["work"]["retrieved"], 0)
        self.assertTrue(all(x == log(512.) for x in result["losses"].values()))
        with self.assertRaises(ValueError):
            observe.replay(ids[:143], 16128, ids[144:], base, view, view)
        bad = list(view)
        bad[-1] = dict(keep=base, safe=base + .01)
        with self.assertRaises(ValueError):
            observe.replay(ids[:144], 16128, ids[144:], base, bad, view)

    def test_evidence_checks(self):
        source = header("packed")
        self.assertEqual(source["blocks"], 1008)
        self.assertEqual(header("ordinary")["blocks"], 48)
        comparison = report.summarize("packed", [dict.fromkeys(report.LEVELS, 2.) for _ in range(40)])
        item = dict(work=dict(retrieved=0, blocks=0, atoms=0, outside=0, changed=0,
                              index_bytes=2996796, max_atoms=0, peak_rate=0., rate_sum=0.),
                    checks=dict.fromkeys(observe.ARMS, 0.),
                    parts={k: dict(count=128, supported=0, gain=0.) for k in ("present", "absent")})
        receipt = dict(source=source, comparison=comparison,
                       evidence=run.aggregate([item] * 40, source["targets"]))
        labels = dict(comparison["levels"], exchange_safe=comparison["levels"]["safe"])
        with patch.object(verify, "previous", return_value=dict(levels=labels)):
            self.assertIn("Supported counts", verify.render(receipt))
            for name in ("index_bytes", "retrieved", "max_atoms", "blocks", "outside",
                         "peak_rate", "changed", "atoms", "mean_rate"):
                bad = deepcopy(receipt)
                bad["evidence"]["work"][name] += 1
                with self.assertRaises(ValueError):
                    verify.validate(bad)
            for k in ("supported", "count", "contribution"):
                bad = deepcopy(receipt)
                bad["evidence"]["parts"]["absent"][k] += 1
                with self.assertRaises(ValueError):
                    verify.validate(bad)
            bad = deepcopy(receipt)
            bad["evidence"]["maximum"]["donor"] = 1.e-8
            with self.assertRaises(ValueError):
                verify.validate(bad)
