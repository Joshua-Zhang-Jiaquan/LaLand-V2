"""Causal and independent checks on manufactured votes. No model or archive is opened."""
from copy import deepcopy
from math import log
import unittest

import numpy as np

from backoff_state import EMPTY
from calibrated_cache import State as Reader
from remote_abstain.shares import predict
from vote_state.observe import trajectory

from region_trust.observe import replay
from region_trust.reference import Products
from region_trust.state import State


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


class Consistency(unittest.TestCase):
    def test_whole_trajectories(self):
        for args in (episode(), episode(524032, 258048)):
            original = trajectory(*args)
            result = replay(original, *args)
            self.assertLess(max(result["errors"].values()), 2.e-10)
            self.assertEqual(result["work"]["pool"]["multiple"], 0)
            self.assertEqual(result["work"]["region"]["multiple"], 128)
            self.assertGreater(result["work"]["region"]["revisits"], 0)
            self.assertGreater(result["work"]["stripe"]["updates"], 0)
            bad = deepcopy(original)
            bad["losses"]["pooled"][43] += .1
            with self.assertRaises(ValueError):
                replay(bad, *args)

    def test_same_forecast_different_outcomes(self):
        opening, start, _, _, rows, groups, _ = episode()
        f = Reader().predict(rows[0], groups[0], start)
        bundle = predict(f, opening, rows[0], groups[0], start)
        prior = State.create(len(opening), "region")
        p = prior.predict(bundle)
        q = Products(len(opening), "region")
        saved = q.forecast(bundle, p)
        a, one = p.observe(5, log(64.))
        b, two = p.observe(6, log(64.))
        self.assertNotEqual(a, b)
        self.assertNotEqual(one.odds, two.odds)
        self.assertEqual(p, prior.predict(bundle))
        q.accept(saved, 5, log(64.), a, prior, one)
        with self.assertRaises(ValueError):
            q.accept(saved, 5, log(64.), a, prior, two)
        self.assertEqual(prior.odds, (0., 0., 0.))

    def test_wrong_geometry_and_changed_reference(self):
        a = list(episode())
        original = trajectory(*a)
        a[1] += 1
        with self.assertRaises(ValueError):
            replay(original, *a)
        a[1] -= 1
        a[-1][5] += 1.
        with self.assertRaises(ValueError):
            replay(original, *a)
