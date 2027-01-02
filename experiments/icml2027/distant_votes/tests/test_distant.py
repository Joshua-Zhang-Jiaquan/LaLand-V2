"""Entirely fabricated IDs and native losses, with no checkpoint or file inputs."""

from itertools import product
from math import exp, log
import unittest

import numpy as np

from distant_votes import COMMON, _Opening, _check_prefix, _observe, _remote, _scan, evaluate


def brute(text, suffix):
    for j in range(4, 0, -1):
        keep = [(p, text[p]) for p in range(len(text)-1, j-1, -1)
                if text[p-j:p] == suffix[-j:]]
        if keep:
            return j, tuple(keep[:4])
    return 0, ()


class Isolated(unittest.TestCase):
    def test_all_suffixes_against_direct_search(self):
        alphabet = (0, 1, 248069)
        sequence = tuple(np.random.default_rng(7).choice(alphabet, 109).tolist())
        values = np.array(sequence, dtype=np.uint32)
        static = _Opening(values)
        for suffix in product((*alphabet, 3), repeat=4):
            expected = brute(sequence, suffix)
            self.assertEqual(static.votes(suffix), expected)
            self.assertEqual(_scan(values, suffix), expected)

    def test_newest_after_longest_and_no_join(self):
        key = (1, 2, 3, 4)
        # One complete long key is older than four short continuations.
        x = np.array([*key, 8]+[4, 7]*6, dtype=np.uint32)
        self.assertEqual(_Opening(x).votes(key), (4, ((4,8),)))
        y = np.array([v for hit in (3,5,7,7,6,7) for v in (*key, hit)],dtype=np.uint32)
        self.assertEqual(_Opening(y).votes(key), (4, ((29,7),(24,6),(19,7),(14,7))))
        z = np.array([0]*12+list(key), dtype=np.uint32)
        self.assertEqual(_Opening(z).votes(key), (0, ()))
        # Overlapping occurrences are distinct votes.
        self.assertEqual(_Opening(np.zeros(10,dtype=np.uint32)).votes((0,)*4),
                         (4, ((9,0),(8,0),(7,0),(6,0))))

    def test_fixed_and_cumulative_bayes(self):
        row = ((18,9),(15,1),(12,9),(5,9))
        for k in range(1,5):
            w = 1/2 if k == 4 else 1/32
            forecasts = np.array([.15,.85])
            expert = (1-w)*forecasts+w*np.array([.75,.25])
            b = q = 1.
            odds = 0.
            for t in (9,1,1,1,9):
                i = int(t == 1)
                actual, fixed, odds, n = _observe(-log(forecasts[i]), odds, k, row, t)
                self.assertEqual(n, (3,1)[i])
                self.assertAlmostEqual(exp(-fixed), (forecasts[i]+expert[i])/2)
                prior = b+q
                b *= forecasts[i]
                q *= expert[i]
                self.assertAlmostEqual(exp(-actual), (b+q)/prior)
                self.assertAlmostEqual(odds, log(q/b))
        self.assertEqual(_observe(2., 12., 0, (), 1), (2.,2.,12.,0))

    def test_fixed_does_not_have_the_online_prefix_bound(self):
        # The same key keeps receiving contrary votes on a periodic observation path.
        text = np.array([1,1,1,1,2], dtype=np.uint32)
        y = np.ones(256, dtype=np.uint32)
        b = np.full(256, .8)
        dynamic, fixed, length, hits = _remote(text, y[:4], y, b)
        np.testing.assert_array_equal(length, np.full(256, 4))
        np.testing.assert_array_equal(hits, np.zeros(256))
        self.assertAlmostEqual((dynamic-b).sum(), log(2.))
        self.assertAlmostEqual((fixed-b).sum(), 256*log(4/3))

    def test_rare_targets_and_enforced_bound(self):
        y = np.full(256, 7, dtype=np.uint32)
        y[64] = 9
        b = np.full(256, 2000., dtype=np.float64)
        x = np.full(11, 7, dtype=np.uint32)
        dyn, fixed, length, hits = _remote(x, x[-4:], y, b)
        self.assertAlmostEqual(fixed[0], log(4))
        self.assertAlmostEqual(dyn[0], fixed[0])
        self.assertAlmostEqual(dyn[1], log(2))
        self.assertAlmostEqual(dyn[64], 2000.+log(2))
        self.assertAlmostEqual(fixed[64], 2000.-log(.75))
        self.assertEqual((length[64], hits[64]), (4, 0))
        self.assertEqual((length[65], dyn[65]), (0, b[65]))
        self.assertEqual((length[66], length[67], length[68], length[69]), (1, 2, 3, 4))
        _check_prefix(dyn,b)
        bad = b.copy()
        bad[0] += log(2)+1e-5
        with self.assertRaises(ValueError):
            _check_prefix(bad,b)


def generated():
    rng = np.random.default_rng(92)
    a,b = rng.integers(1000,248070,(2,4096),dtype=np.uint32)
    common = rng.integers(1000,248070,COMMON,dtype=np.uint32)
    y = rng.integers(1000,248070,256,dtype=np.uint32)
    base = rng.uniform(.2,9.,256)
    # The first winning four-key successor in the intact stack is common[0].
    common[-4:] = a[-4:] = [1,2,3,4]
    y[0] = common[0] = 5
    a[100:125] = [v for successor in (12,14,12,12,13) for v in (8,9,10,11,successor)]
    y[10:15] = [8,9,10,11,12]
    return a,b,common,y,base


class Complete(unittest.TestCase):
    def test_registered_geometry_and_mutation(self):
        args = generated()
        for x in args:
            x.flags.writeable = False
        actual = evaluate(*args)
        self.assertEqual(tuple(actual), ("native","recent","full","exchanged","remote",
                                         "swapped","fixed","length","hits"))
        for v in actual.values():
            self.assertEqual(v.shape, (256,))
            self.assertEqual(v.dtype, np.float64)
        # The 4K posterior cannot see the join. The full keyed prior adds 1/64.
        b = args[-1][0]
        for name in ("recent","exchanged","remote","fixed","swapped"):
            self.assertEqual(actual[name][0], b)
        self.assertAlmostEqual(actual["full"][0], -log((63*exp(-b)+1)/64))
        self.assertEqual((actual["length"][0], actual["hits"][0]), (0, 0))
        self.assertEqual((actual["length"][14], actual["hits"][14]), (4, 2))
        for key in ("remote","swapped"):
            _check_prefix(actual[key], actual["recent"])
        # Alter unaccepted IDs and future NLLs only. Even the next decision's
        # remote length is determined by visible context before its observation.
        a,donor,common,y,native = args
        z,n = y.copy(), native.copy()
        z[44:] = 98
        n[44:] = 15.
        different = evaluate(a,donor,common,z,n)
        for key in actual:
            stop = 45 if key == "length" else 44
            np.testing.assert_array_equal(actual[key][:stop],different[key][:stop])

    def test_bad_inputs(self):
        args = list(generated())
        x = args[0]
        for i,v in ((0,x[:2048]), (0,x[:-1]), (0,np.resize(x,131072)), (1,x.astype(np.int64)),
                    (1,np.resize(x,8192)), (2,args[2][1:]), (2,args[2].reshape(2,-1)),
                    (3,np.full(256,248070,dtype=np.uint32)), (3,args[3][:-1]),
                    (4,np.full(256,np.inf)), (4,np.full(256,-.01)), (4,args[4].astype(np.float32))):
            with self.subTest(i=i,shape=v.shape), self.assertRaises(ValueError):
                evaluate(*args[:i],v,*args[i+1:])
