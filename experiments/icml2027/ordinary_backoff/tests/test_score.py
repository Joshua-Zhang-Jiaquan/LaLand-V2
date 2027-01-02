from math import log
import unittest

import numpy as np

from ordinary_backoff import LEVELS, SOURCES, decisions, frozen, score, stats


class Score(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.doc = self.rng.integers(0, 270, 16384, dtype="<u4")
        self.native = self.rng.uniform(0.1,9.,256)

    def test_reference_only_and_source_exclusion(self):
        self.assertEqual(frozen()["header"]["arm"], "F2")
        keys = [(d,n) for d in SOURCES for n in range(64)]
        shared = [k for k in keys if k[1] in (3,5,7,61)]
        order = score.roster(keys, shared)
        self.assertEqual(len(order),240)
        self.assertEqual(order[:6],[0,1,2,4,6,8])
        self.assertTrue(all(keys[i] not in shared for i in order))
        for rows,skip in ((keys[::-1],shared), (keys,shared[1:]), (keys,[*shared[:15],shared[0]]),
                          (keys,keys[:16])):
            with self.assertRaises(ValueError):
                score.roster(rows,skip)

    def test_visibility_and_views(self):
        # Plant a repeat in the opening. The first target matches a past continuation.
        x = self.doc.copy()
        x[16124:16128] = x[53:57]
        x[16128] = x[57]
        rows, groups = score.lists(x)
        self.assertTrue(rows[0])
        self.assertEqual(groups[0], ((),(),()))
        alternate = x.copy()
        alternate[-185:] += 1
        after = score.lists(alternate)
        self.assertEqual(rows[:72],after[0][:72])
        self.assertEqual(groups[:72],after[1][:72])
        a = score.policy(x,self.native)[0]
        b = score.policy(alternate, self.native)[0]
        self.assertTrue(np.array_equal(a[:,:71], b[:,:71]))
        # A changed first target can affect that loss but not its forecast.
        self.assertEqual(score.lists(x)[0],rows)

    def test_shifted_exchange_and_no_new_neural_terms(self):
        x,err,hits = score.one(self.doc, self.doc.copy(), self.native)
        np.testing.assert_array_equal(x[0], self.native)
        np.testing.assert_array_equal(x[-1], x[-2])
        self.assertLess(err[0],2e-10)
        self.assertTrue(np.max(err[1:]) <= log(2)+2e-10)
        self.assertEqual(hits[1],hits[2])
        with self.assertRaises(ValueError):
            score.lists(self.doc.astype(np.uint64))

    def test_zero_hits(self):
        data = np.arange(16384,dtype="<u4")
        x,e,c = score.one(data, data, self.native)
        np.testing.assert_array_equal(x,np.stack([self.native]*len(LEVELS)))
        self.assertEqual(stats.term_counts([c]).sum(),0)

    def test_all_same_and_id_limit(self):
        x = np.full(4096,248069,dtype="<u4")
        arr, errors, support = score.policy(x,self.native)
        self.assertEqual(support["four"],256)
        self.assertEqual(support["short"],0)
        np.testing.assert_array_equal(arr[4],arr[2])
        x[7] += 1
        with self.assertRaises(ValueError):
            score.lists(x)


class Summary(unittest.TestCase):
    def test_exact_reciprocal_sampling(self):
        rng = np.random.Generator(np.random.PCG64(42))
        w = stats.weights()
        self.assertEqual(w.shape,(10000,120))
        x = np.arange(120,dtype=float)
        expected = np.zeros(10000)
        for off in range(0,120,30):
            idx = rng.integers(0,30,(10000,30))
            expected += x[idx+off].mean(axis=1)/4
        np.testing.assert_allclose(w@x,expected,rtol=0,atol=1e-12)
        # No crossover between domains in any draw.
        np.testing.assert_allclose(w.reshape(10000,4,30).sum(axis=2),.25)

    def test_mixed_sign_and_slots(self):
        a = np.full((240,len(LEVELS),256),4.)
        a[:,4,::32] -= .32
        a[:,5,:] -= .02
        a[0:2,5] += 2.
        a[:,6] += 1.
        out=stats.analyze(a,np.full(240,5.),np.zeros((240,4)),np.zeros((240,3,3),int))
        self.assertAlmostEqual(out["estimates"]["short_keys"]["mean"],.01)
        self.assertAlmostEqual(out["slots"]["first"]["short_keys"]["mean"],.32)
        self.assertEqual(out["slots"]["other"]["short_keys"]["mean"],0.)
        self.assertFalse(out["decision"]["extra_history"])
        self.assertFalse(out["decision"]["all_pass"])
        self.assertEqual(out["estimates"]["more_history"]["negative"],1)
        self.assertEqual(out["estimates"]["opening"]["positive"],119)
        self.assertEqual(out["decision"],decisions(out["estimates"]))

    def test_same_views_do_not_pass(self):
        x = np.ones((240,len(LEVELS),256))
        longer = np.ones(240)
        counts = np.zeros((240,3,3),int)
        errors = np.zeros((240,4))
        actual = stats.analyze(x,longer,errors,counts)
        self.assertFalse(any(actual["decision"].values()))
        self.assertEqual(actual["radius"],0.)
        with self.assertRaises(ValueError):
            stats.analyze(x,longer,errors+1.,counts)
        counts[12,2,2]=2
        with self.assertRaises(ValueError):
            stats.analyze(x,longer,errors,counts)
