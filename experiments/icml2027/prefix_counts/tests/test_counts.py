"""Synthetic-only tests of actual prefix arithmetic and blocked prediction."""

from fractions import Fraction
import math
import unittest

import numpy as np
import torch

from copy_calibration import fit
from signature_gate import core
from prefix_counts import address as a, counter as c, scalar, score as s, stream


def reader(both=True):
    obj = object.__new__(fit.mix.Frozen)
    obj.coef = torch.zeros(17, dtype=torch.float64)
    obj.coef[0] = float(both)
    obj.reader = fit.mix.receipts.synthetic_reader()
    return obj


def make_pair(data, positions):
    pages = [np.full(16, -1) if n < 0 else data[16 * n : 16 * n + 16] for n in positions]
    return data[-16:], np.stack(pages), np.array(positions)


class Counts(unittest.TestCase):
    def test_recount_and_reset(self):
        rng = np.random.default_rng(53)
        table = c.Prefix()
        row = rng.integers(0, 11, 1024)
        self.assertEqual(table.table.nbytes, 992280)
        for end in range(32, len(row), 32):
            prefix = row[:end]
            table.append(prefix[-32:])
            for pos in ([0, -1], [end // 16 - 2, 0] if end > 32 else [0, -1]):
                item = table.read(prefix, make_pair(prefix, pos))
                y = row[end : end + 32]
                b = table.fallback(item, y)
                c.outside_reference(prefix, item, y, b)
                n = end - 16 * (1 + sum(v >= 0 for v in pos))
                self.assertEqual(n, item.outside)
                self.assertTrue((b > 0).all())
                self.assertEqual(table.table.sum(), end)
        self.assertFalse(c.Prefix().table.any())

    def test_exclude_query_and_both_raw_even_if_not_retained(self):
        ids = np.r_[np.full(16, 3), np.full(16, 7), np.full(16, 3), np.full(16, 3)]
        t = c.Prefix()
        t.append(ids)
        u = t.read(ids, make_pair(ids, [0, 2]))
        self.assertEqual(u.counts.sum(), 0)
        self.assertEqual(u.outside, 16)
        y = np.tile([7, 3], 16)
        b = t.fallback(u, y)
        self.assertAlmostEqual(b[0], (16 + 1 / c.VOCAB) / 17)
        self.assertAlmostEqual(b[1], 1 / c.VOCAB / 17)
        t.append(y)
        with self.assertRaises(ValueError):
            t.fallback(u, y)

    def test_bad_inputs(self):
        x = np.arange(64)
        for bad in (x[:33], x - 1, x + c.VOCAB, x * 1.0, x[None]):
            with self.assertRaises(ValueError):
                c.Prefix().append(bad)
        t = c.Prefix()
        t.append(x)
        for pair in ([0, 0], [2, 3], [-1, 1], [0, -2]):
            with self.assertRaises(ValueError):
                t.read(x, make_pair(x, pair))
        q, p, ix = make_pair(x, [1, 0])
        with self.assertRaises(ValueError):
            t.read(x, (q, p[::-1], ix))

    @torch.inference_mode()
    def test_prefix_invariance(self):
        x = np.random.default_rng(73).integers(0, 80, 16384)
        y = x.copy()
        y[-256:] = (x[-256:] + 17) % 80
        r = reader()
        data = [next(stream.natural(k, fit.mix, audit=True)) for k in (x, y)]
        self.assertFalse(np.array_equal(data[0][1].ids, data[1][1].ids))
        for field in ("positions", "counts", "query", "pages"):
            np.testing.assert_array_equal(*[getattr(u, field) for u, _ in data])
        arms = []
        for u, _ in data:
            b = a.prepare([u], r, s.generator(25091))
            arms.append(b.arms(s.grid(), audit=True))
        self.assertTrue(all(torch.equal(v, arms[1][k]) for k, v in arms[0].items()))

    def test_normalized_distribution(self):
        x = np.arange(64)
        t = c.Prefix()
        t.append(x)
        obs = t.read(x, make_pair(x, [1, 2]))
        b = t.exclude(np.r_[obs.query, obs.pages.ravel()], np.arange(c.VOCAB))
        self.assertTrue(
            math.isclose(((b + 1 / c.VOCAB) / (obs.outside + 1)).sum(), 1, abs_tol=1e-12)
        )


class Intervention(unittest.TestCase):
    def test_duplicate_consistency_and_sentinels(self):
        x = np.array([[9, 3, 9, 4, -1, 3]])
        v = np.array([[1000, 0, 1000, 2, 0, 0]])
        out = a.reassign(x, v, s.generator(25092))
        self.assertEqual(out[0, 0], out[0, 2])
        self.assertEqual(out[0, 1], out[0, 5])
        self.assertEqual(out[0, 4], 0)
        self.assertEqual(sorted(out[0, [0, 1, 3]].tolist()), [0, 2, 1000])
        v[0, 2] = 0
        with self.assertRaises(ValueError):
            a.reassign(x, v, s.generator(25092))

    def test_tilt_scalar(self):
        rng = np.random.default_rng(150)
        x = rng.random((10, 4, 32))
        x[0, :, 16:] = 0
        x[2, 0, :] = 0
        x[7, :3, 9] = 1e-35
        raw = torch.from_numpy(x)
        count = torch.from_numpy(rng.integers(0, 524289, (10, 32)))
        for theta in a.THETA:
            v = a.tilt(raw, count, theta, audit=True)
            for j in range(10):
                for slot in range(4):
                    ref = scalar.tilt(x[j, slot].tolist(), count[j].tolist(), theta)
                    np.testing.assert_allclose(ref, v[j, slot].numpy(), rtol=2e-14, atol=0)
        self.assertIs(a.tilt(raw, count, 0), raw)

    def test_fixed_threshold_ties(self):
        ids = torch.tensor([[1, 1, 8] + [-1] * 29])
        w = torch.zeros(1, 4, 32, dtype=torch.float64)
        w[0, :, :3] = torch.tensor(
            [[0.15, 0.15, 0.25], [0.125, 0.125, 0.25], [0.1, 0.1, 0.25], [0, 0, 0]]
        )
        fallback = torch.tensor([[0.2, 0.1, 0.25, 1.0]])
        self.assertEqual(a.propose(ids, w, fallback).tolist(), [[1, -1, -1, -1]])

    @torch.inference_mode()
    def test_proposed_probabilities(self):
        ids = np.random.default_rng(51).integers(0, 24, 16384).astype(np.uint32)
        records = list(stream.natural(ids, fit.mix, audit=True))
        x, y = zip(*records, strict=True)
        for both in (True, False):
            b = a.prepare(x, reader(both), s.generator(25091))
            weights = b.arms(s.fixed({"counts": 1.0, "shuffle": -1.0}), audit=True)
            score = s.score(b, weights, y)
            for key, mass in weights.items():
                for i, v in enumerate(y):
                    expected = 0.0
                    for slot in range(4):
                        den = max(1.0, math.fsum(b.weights[i, slot].tolist()))
                        total = math.fsum(mass[i, slot].tolist()) / den
                        active = (
                            math.fsum(
                                w
                                for w, z in zip(
                                    mass[i, slot].tolist(), b.ids[i].tolist(), strict=True
                                )
                                if z == int(v.ids[slot])
                            )
                            / den
                        )
                        expected -= math.log((1 - total / 2) * float(v.fallback[slot]) + active / 2)
                    self.assertAlmostEqual(expected, score[key][i, 0], places=11)
                    self.assertAlmostEqual(-np.log(v.fallback[4:]).sum(), score[key][i, 1])
            model = core.Model([0] * 17, [["00" * 16, 1, 1, 1]])
            gate = core.Cutoff(0, Fraction(1, 2))
            results = s.linked_decisions(b, weights, model, gate)
            self.assertEqual([r[-1] for r in results["native"]], b.original.tolist())

    def test_fit_ties_and_sign(self):
        values = {n: np.ones((32, 2)) for n, _, _ in s.grid()}
        result = s.select(values)
        self.assertEqual(result["fitted"], {"counts": 0.0, "shuffle": 0.0})
        values["counts_3"][:, 0] = 0.5
        self.assertEqual(s.select(values)["fitted"]["counts"], -1.0)

    def test_requires_both_and_safety(self):
        record = dict(exact=5, accepted_exact=4, accepted_wrong=2)
        trial = {"all": {"scores": {"native": record, "counts": record.copy()}}}
        text = dict(paired={k: dict(interval95=[-2.0, -1.0]) for k in ("shuffle", "native")})
        self.assertTrue(s.eligible(text, trial))
        for k in record:
            changed = trial["all"]["scores"]["counts"]
            changed[k] += 1 if k == "accepted_wrong" else -1
            self.assertFalse(s.eligible(text, trial))
            changed[k] = record[k]
        text["paired"]["shuffle"]["interval95"][1] = 0
        self.assertFalse(s.eligible(text, trial))

    def test_paired_resampling(self):
        gaps = np.zeros((3072, 2))
        gaps[:, 0] = np.arange(3072) % 7
        gaps[:, 1] = -gaps[:, 0]
        result = s.intervals(gaps)
        np.testing.assert_allclose(
            result["native"]["interval95"], -np.array(result["shuffle"]["interval95"])[::-1]
        )
        self.assertEqual(result["native"]["higher_loss"], result["shuffle"]["lower_loss"])
