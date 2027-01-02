"""Exhaustive generated laws and structural controls with no real histories."""

from math import exp, fsum, log
from unittest import TestCase

import numpy as np

from new_pairs import header, report, run
from new_pairs.state import Bank


class TestState(TestCase):
    @classmethod
    def setUpClass(cls):
        # The common type occurs everywhere. Each page has two private types.
        # Given common ID 0 only the second private type may earn credit.
        cls.words = tuple(np.tile(np.array([0, 2*j+1, 2*j+2, 0], "<u4"), 3072)
                          for j in range(23))
        cls.model = Bank.build(cls.words)
        cls.ctx = np.array([49]*15 + [0], "<u4")
        cls.prior = -log(1/50)

    def test_all_probabilities(self):
        state = self.model.start()
        for index in range(4):
            prediction = state.read(self.ctx)
            self.assertEqual(prediction.length, 0)
            result = [prediction.observe(y, self.prior)[0] for y in range(50)]
            for k in ("state", "pooled", "disabled", "base"):
                self.assertAlmostEqual(fsum(exp(-getattr(x, k)) for x in result), 1., places=13)
            self.assertEqual(result[2].owner, 0)
            self.assertEqual(result[4].owner, 1)
            self.assertIsNone(result[1].owner)
            self.assertLess(result[2].state, self.prior)
            self.assertGreater(result[1].state, self.prior)
            self.assertGreater(result[2].disabled, self.prior)
            self.assertGreater(result[0].state, self.prior)
            if index == 0:
                self.assertAlmostEqual(result[2].state, result[2].pooled)
                p = .5/50 + .5*((1.-1/64)/50 + 1/(64*23))
                self.assertAlmostEqual(exp(-result[2].state), p, places=14)
            else:
                self.assertLess(result[2].state, result[2].pooled)
            _, state = prediction.observe(2, self.prior)

    def test_extreme_nll(self):
        record, state = self.model.start().read(self.ctx).observe(2, 5000.)
        self.assertAlmostEqual(record.state, log(46*64))
        self.assertGreater(record.disabled, 4999.)
        self.assertEqual(state.step, 1)
        self.assertTrue(all(np.isfinite(state.weights)))

    def test_prefix_and_order(self):
        a, b = self.model.start(), Bank.build(self.words[::-1]).start()
        ids = np.array([49]*15+[0, 2, 0, 4, 49, 4], "<u4")
        for pos in range(16, len(ids)):
            x = a.read(ids[pos-16:pos])
            y = b.read(ids[pos-16:pos])
            altered = ids.copy()
            altered[pos:] = 48
            z = a.read(altered[pos-16:pos])
            args = int(ids[pos]), self.prior
            self.assertEqual(x.observe(*args)[0], z.observe(*args)[0])
            p, a = x.observe(*args)
            q, b = y.observe(*args)
            for k in ("state", "pooled", "base"):
                self.assertAlmostEqual(getattr(p, k), getattr(q, k), places=12)

    def test_no_types_and_repeated_gate(self):
        bank = Bank.build((self.words[0],)*23)
        state = bank.start()
        for i in range(3):
            p = state.read(self.words[0][:16])
            result, later = p.observe(0, self.prior)
            self.assertEqual((p.length, p.counts), (16, ((0, 23*3068),)))
            self.assertAlmostEqual(result.state, result.base)
            self.assertEqual(state.gates[:2], later.gates[:2])
            self.assertNotEqual(state.gates[2], later.gates[2])
            if i == 0:
                self.assertAlmostEqual(exp(-result.base), (1-47/128)/50+47/128)
            else:
                self.assertLess(result.base, previous)
            previous, state = result.base, later

    def test_trajectory(self):
        rng = np.random.default_rng(335)
        pages = tuple(rng.integers(0, 75000, 12288, dtype=np.uint32) for _ in range(23))
        ids = pages[1][-4096:].copy()
        ids[-120:] = rng.integers(0, 75000, 120, dtype=np.uint32)
        signal = run._bank(pages)
        a, checks, work = run.episode(signal, ids, np.full(256, 5.), True)
        b, _, empty = run.episode(signal, ids, np.full(256, 5.), False)
        self.assertIsNone(empty)
        self.assertEqual(b, {k: a[k] for k in b})
        self.assertLess(max(checks[:4]), 2.e-9)
        self.assertGreaterEqual(work["repeated"], 136)
        self.assertEqual(work["strict_repeat"], 0)
        self.assertEqual(sum(work["lengths"]), 256)

    def test_bad_inputs(self):
        x = self.model.start()
        for v in (True, 0., -1, 248070):
            with self.assertRaises(ValueError):
                x.read(self.ctx).observe(v, self.prior)
        with self.assertRaises(ValueError):
            x.read(self.ctx).observe(1, float("nan"))


class TestFamilies(TestCase):
    def test_whole(self):
        meta = header()["parent"]
        self.assertEqual((meta["total"], meta["step"]), (286720, 11778))
        splits = (0, 1)*60
        rng = np.random.default_rng(58)
        for levels, summarize, check in (
                (report.STATE, report.state_summary, report.state_check),
                (report.COPY, report.copy_summary, report.copy_check)):
            v = rng.standard_normal((240, len(levels)))*.001 + 3.
            v[:, 0] -= .05
            z = summarize(v, splits, (False,)*120)
            self.assertTrue(all(z["decisions"].values()))
            z["decisions"][next(iter(z["decisions"]))] = False
            with self.assertRaises(ValueError):
                check(z)
            v[:, 1] = v[:, 0]
            bad = summarize(v, splits, (False,)*120)
            self.assertFalse(any(bad["decisions"].values()))
