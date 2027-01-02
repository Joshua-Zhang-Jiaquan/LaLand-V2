"""Generated checks. No training source, private archive or model inference."""
from copy import deepcopy
import unittest

import numpy as np

from ordinary_backoff import SOURCES, score
from ordinary_backoff.stats import weights
from single_backoff import PAIRS, READERS, VIEWS, decide, inputs, run, stats, table


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g = np.random.default_rng(6)
        cls.doc = g.integers(0,230,16384,dtype="<u4")
        cls.doc[16124:16129] = cls.doc[12:17]
        cls.terms = g.uniform(.1,10.,(3,256))
        x = g.uniform(.4,9.,(240,3,3,256))
        x[:,2,1] = x[:,2,0] - g.uniform(.02,.06,(240,256))
        x[:,2,2] = x[:,2,1] - g.uniform(-.002,.002,(240,256))
        support = g.integers(0,2,(240,256),dtype=np.int8).astype(bool)
        cls.x = x
        cls.support = support
        cls.example = stats.panel(x,support)
        cls.known = {"levels":{old:cls.example["cells"][k]["levels"]["L"]
                               for k,old in VIEWS.items()}}
        cls.counts = {"by_domain":{d:{"effects":{"sparse16":{"length":{"unsupported":{
            "n":int((~s).sum())}}}}} for d,s in zip(SOURCES,support.reshape(4,60,256))}}

    def test_frozen_parents(self):
        old,prior = inputs()
        self.assertEqual(old["terms"],prior["terms"])
        self.assertEqual(old["documents"],240)
        self.assertEqual(prior["pooled"]["effects"]["sparse16"]["length"]["unsupported"]["n"],34310)

    def test_exact_paths_and_causality(self):
        values,seen = run.one(self.doc,self.terms)
        self.assertTrue(seen[0])
        for j,row in enumerate(self.terms):
            self.assertTrue(np.array_equal(values[0,j],row))
            for v,crop in enumerate((self.doc[-4096:],self.doc),1):
                a,_,_ = score.policy(crop,row)
                np.testing.assert_array_equal(a[4],values[v,j])
        doc = self.doc.copy()
        doc[-24:] += 421
        changed = self.terms.copy()
        changed[:,-24:] += 6.
        b,e = run.one(doc,changed)
        np.testing.assert_array_equal(values[:,:,:-24],b[:,:,:-24])
        np.testing.assert_array_equal(seen[:-24],e[:-24])
        a = self.doc.copy()
        a[:12288] = 133
        b,e = run.one(a,self.terms)
        np.testing.assert_array_equal(values[:2],b[:2])
        self.assertFalse(e[0])

    def test_readout_identity(self):
        p = self.terms[[1,1,1]]
        z,_ = run.one(self.doc,p)
        np.testing.assert_array_equal(z[:,0],z[:,1])
        np.testing.assert_array_equal(z[:,1],z[:,2])
        with self.assertRaises(ValueError):
            run.one(self.doc,p[:2])

    def test_pair_bootstrap_ratio_of_means(self):
        # Recreate the draws without a weight matrix. The same document appears
        # in all three methods, and the two members of a pair are inseparable.
        p = self.x[:,2].mean(axis=-1).reshape(4,30,2,3).mean(2)
        rng = np.random.Generator(np.random.PCG64(42))
        boot = np.zeros((10000,3))
        for d in range(4):
            ids = rng.integers(0,30,size=(10000,30))
            for j in range(30):
                boot += p[d,ids[:,j]]
        boot /= 120
        q = self.example["cells"]["adaptive16"]["effects"]
        for name,(a,b,den) in PAIRS.items():
            ratio = 100*(boot[:,a]-boot[:,b])/boot[:,den]
            np.testing.assert_allclose(q[name]["percent_ci95"],
                np.quantile(ratio,(.025,.975)),atol=5e-12,rtol=0)
        self.assertTrue(self.example["decision"]["both"])

    def test_no_direction_without_variation(self):
        w = weights()
        v = np.tile([8.,6.,6.],(240,1))
        for matrix in (v, v*np.arange(1,241)[:,None], np.zeros_like(v)):
            result = stats.compare(matrix,w)
            self.assertFalse(decide({"adaptive16":result})["both"])
            self.assertTrue(all(not x["varied"] for x in result["effects"].values()))
        self.assertIsNone(result["effects"]["extra_read"]["percent_ci95"])

    def test_degenerate_partner_suspends_both_primary_tests(self):
        w = weights()
        x = self.x[:,2].mean(axis=-1)
        suspended = dict(evaluable=False,equal_reads=None,within_margin=None,both=None)
        for a,b in ((1,2),(0,1)):
            altered = x.copy()
            altered[:,a] = altered[:,b]
            comparison = stats.compare(altered,w)
            first,second = (comparison["effects"][k] for k in ("equal_reads","extra_read"))
            self.assertNotEqual(first["varied"],second["varied"])
            self.assertEqual(decide({"adaptive16":comparison}),suspended)
        cells = deepcopy(self.example["cells"])
        cells["adaptive16"]["effects"]["extra_read"]["percent_ci95"] = None
        self.assertEqual(decide(cells),suspended)

    def test_strict_margin(self):
        cells = deepcopy(self.example["cells"])
        e = cells["adaptive16"]["effects"]
        e["extra_read"]["percent_ci95"][1] = .1
        self.assertFalse(decide(cells)["within_margin"])
        e["equal_reads"]["percent_ci95"][0] = 0.
        self.assertFalse(decide(cells)["equal_reads"])

    def test_projections(self):
        table.reconcile(self.example,self.known,self.counts)
        gain = self.x[:,2,0] - self.x[:,2,1]
        for name,mask in (("vote",self.support),("other",~self.support)):
            self.assertAlmostEqual(self.example["votes"][name]["gain"],gain[mask].sum()/61440)
        for path in (("votes","vote","by_domain","math"),("votes","other","gain"),
                     ("cells","adaptive16","effects","extra_read","percent"),
                     ("cells","native4","levels","L","mean"),
                     ("cells","adaptive4","effects","both","ties"),
                     ("decision","both")):
            sample = deepcopy(self.example)
            obj = sample
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] += 1
            with self.assertRaises(ValueError):
                table.reconcile(sample,self.known,self.counts)

    def test_reject_nonfinite_or_truncated(self):
        with self.assertRaises(ValueError):
            stats.panel(self.x[:-1],self.support)
        bad = self.x.copy()
        bad[1,1,1,1] = np.nan
        with self.assertRaises(ValueError):
            stats.panel(bad,self.support)

    def test_require_join(self):
        docs = np.broadcast_to(self.doc,(256,16384))
        keys = [(d,i) for d in SOURCES for i in range(64)]
        common = [k for k in keys if k[1] in (0,10,11,31)]
        def make(val):
            return np.broadcast_to(np.full(256,float(val)),(256,256))
        a = (docs,keys,dict(native=make(1),f2_native=make(3)),common)
        b = (docs,keys,dict(native=make(2),f2_native=make(3)),common)
        rows,_,native = run.join(a,b)
        self.assertEqual(len(rows),240)
        self.assertEqual(native[34,:,188].tolist(),[1.,2.,3.])
        for bad in ((docs,keys[::-1],b[2],common),(docs,keys,b[2],common[::-1]),
                    (docs,keys,dict(native=make(2),f2_native=make(4)),common),
                    (docs.copy(),keys,b[2],common)):
            with self.assertRaises(ValueError):
                run.join(a,bad)


if __name__=="__main__":
    unittest.main()
