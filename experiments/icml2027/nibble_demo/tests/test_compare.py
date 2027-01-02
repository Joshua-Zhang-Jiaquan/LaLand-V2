"""Retrospective score, word and residual-mass tests on generated arrays."""

from unittest import TestCase

import numpy as np

from nibble_demo import audit


def law():
    return dict(known=np.full(256, 2, np.int32), known_mass=np.full((256, 2), .25),
                tail=np.full(256, 2.), winner=np.zeros(256, np.int32),
                choices=np.tile(np.array([0, 1] + [-1]*60, np.int32), (256, 1)),
                novel_best=np.zeros(256), novel_winner=np.full(256, 2, np.int32),
                shifts=np.zeros((256, 400)), normalization=np.ones(256))


def label():
    return np.full(256, 2.), np.ones(256, dtype=bool)


class TestAudit(TestCase):
    def test_tie(self):
        m = np.array([[1., 1.], [1., 0.]], np.float32)
        a = np.array([[0., 1.], [.5, .75]], np.float32)
        row = audit.scores(a, m)
        self.assertEqual((row["changed"], row["strict"], row["outside"]), (2, 1, 3))
        self.assertEqual(row["peak_margin"], 1.)

    def test_single_ulp(self):
        a = np.ones((2, 2), np.float32)
        m = a.copy()
        a[1, 1] = np.nextafter(np.float32(1.), np.float32(2.))
        row = audit.scores(a, m)
        self.assertEqual((row["changed"], row["strict"], row["outside"]), (1, 0, 0))

    def test_mass_and_order(self):
        a, ref = law(), law()
        a["known_mass"][0, 0] = .375
        a["tail"][0] = 1.5
        a["choices"][3, :2] = (1, 0)
        row = audit.words(label(), label(), a, ref, np.full(256, .25))
        self.assertEqual((row["choices"], row["sets"]), (1, 0))
        self.assertEqual((row["peak_tv"], row["mean_tv"]), (.125, .125/256))
        with self.assertRaises(ValueError):
            audit.words(label(), label(), a, ref, np.full(256, 1.))

    def test_greedy(self):
        a, ref = law(), law()
        x = label()
        x[1][1] = False
        with self.assertRaises(ValueError):
            audit.words(x, label(), a, ref, np.full(256, .25))
        a["winner"][1] = 1
        row = audit.words(x, label(), a, ref, np.full(256, .25))
        self.assertEqual((row["greedy"], row["lost"], row["fixed"]), (1, 1, 0))

    def test_bad_numbers(self):
        for bad in (np.nan, np.inf):
            a = np.full((1, 1), bad, np.float32)
            with self.assertRaises(ValueError):
                audit.scores(a, a)
            r = law()
            r["shifts"][0, 0] = bad
            with self.assertRaises(ValueError):
                audit.words(label(), label(), r, law(), np.full(256, .25))

    def test_veto(self):
        x = np.zeros((1, 1), np.float32)
        row = dict(audit.scores(x, x), **audit.words(label(), label(), law(), law(),
                                                    np.full(256, .25)))
        data = [{k: dict(row, terms=258*12288, queries=258) for k in audit.PAIRS} for _ in range(64)]
        self.assertTrue(audit.summarize(data)["eligible"])
        data[63]["S_R"]["changed"] = 1
        result = audit.summarize(data)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["comparisons"]["S_R"]["terms"], 202899456)
        with self.assertRaises(ValueError):
            audit.summarize(data[:-1])
