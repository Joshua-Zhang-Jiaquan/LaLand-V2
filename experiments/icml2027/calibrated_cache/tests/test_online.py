from math import exp, log
import unittest

import numpy as np

from backoff_state import EMPTY
from calibrated_cache import FRACTIONS, State
from calibrated_cache.measure import redistribute
from calibrated_cache.reference import products
from copy_path import State as Tracker


class Stream(unittest.TestCase):
    def test_exact_support_duplicates_and_gate_isolation(self):
        row = ((15,4,4),(14,1,6),(12,1,6),(11,2,6))
        s = State()
        f = s.predict(row,EMPTY,40)
        self.assertEqual(f.histogram, ((1,2/3),(2,1/3)))
        self.assertEqual(f.base, 1.-47/128)
        self.assertEqual(f, s.predict(row,EMPTY,40))
        nll, after = f.observe(1,8.)
        self.assertEqual(nll, f.loss(1,8.))
        self.assertEqual(after.short, s.short)
        self.assertNotEqual(after.exact, s.exact)
        self.assertAlmostEqual(f.constant(2,1.),-log((exp(-1)+1/3)/2))
        short = (((30,5),), (), ())
        p = after.predict((),short,41)
        self.assertEqual(p.base, f.base)
        _, changed = p.observe(4,2.)
        self.assertEqual(after.exact, changed.exact)
        self.assertNotEqual(after.short, changed.short)
        abstained = changed.predict((),EMPTY,42)
        nll, empty = abstained.observe(5,4.)
        self.assertEqual((nll,empty.exact,empty.short),(4.,changed.exact,changed.short))
        self.assertEqual(abstained.atoms, ())

    def test_short_histogram(self):
        group = (((25,8),(24,8),(23,7)), ((24,8),(23,7)), ((24,8),))
        p = State().predict((),group,30)
        # P(8) moves from 2/3 to 7/12 and then 19/24.
        self.assertAlmostEqual(dict(p.histogram)[8],19/24)
        rows = tuple(tuple((90-8*j-i,4*j+i) for i in range(4)) for j in range(3))
        all_ids = State().predict((),rows,100)
        self.assertEqual(len(all_ids.atoms), 12)
        self.assertAlmostEqual(sum(exp(-all_ids.loss(y,log(13))) for y in range(13)), 1.)
        self.assertGreater(all_ids.loss(12,log(13)),log(13))
        self.assertAlmostEqual(all_ids.constant(12,log(13)),log(13*32/31))

    def test_dense_updates_and_regret(self):
        rng = np.random.default_rng(42)
        s = State()
        weights = np.ones((2,4))
        losses = np.zeros((2,4))
        incurred = np.zeros(2)
        for i in range(256):
            j = i%2
            ids = rng.integers(0,9,4).tolist()
            posts = tuple((12-k,y) for k,y in enumerate(ids))
            exact, group = ((), (posts,(),())) if j else (tuple((*p,4) for p in posts), EMPTY)
            f = s.predict(exact,group,100+i)
            b = rng.dirichlet(np.ones(9))
            hist = np.bincount(ids,minlength=9)/4
            experts = np.array([(1-rate)*b+rate*hist for rate in FRACTIONS])
            pred = np.average(experts,weights=weights[j],axis=0)
            nll = -np.log(b)
            observed = [f.loss(y,float(nll[y])) for y in range(9)]
            np.testing.assert_allclose(observed,-np.log(pred),rtol=0,atol=2e-13)
            y = int(rng.integers(9))
            value,s = f.observe(y,float(nll[y]))
            losses[j] -= np.log(experts[:,y])
            weights[j] *= experts[:,y]
            weights[j] /= weights[j].sum()
            incurred[j] += value
            self.assertLessEqual(max(incurred-losses.min(1)), log(4)+1e-11)
        with self.assertRaises(ValueError):
            s.predict((),EMPTY,356)

    def test_extreme_tail(self):
        values = [7]*64+[5]*64
        rows = [((10,7,6),)]*128
        refs = products(values,[2000.]*128,rows,[EMPTY]*128)
        s = State()
        for i,y in enumerate(values):
            f = s.predict(rows[i],EMPTY,100+i)
            loss,s = f.observe(y,2000.)
            self.assertAlmostEqual(loss,refs[i][0],delta=1e-10)

    def test_no_illegal_entries_or_targets(self):
        with self.assertRaises(ValueError):
            State(step=257)
        for row,group in ((((12,1,4),),EMPTY), ((),(((12,1),),(),())),
                          (((10,3,4),),(((10,1),),(),()))):
            with self.assertRaises(ValueError):
                State().predict(row,group,12)
        forecast = State().predict((),EMPTY,12)
        for y,loss in ((True,1.), (-1,0.), (2,-1.), (3,float("nan")), (4,True)):
            with self.assertRaises(ValueError):
                forecast.observe(y,loss)

    def test_uniform_changes_assignment_only(self):
        first = Tracker().predict(((20,3,4),),50)
        _,s = first.observe(3,7.)
        f = s.predict(((35,4,5),(33,4,5),(21,8,5)),51)
        before = f.predictive
        alt = redistribute(f)
        self.assertEqual(before.base,alt.base)
        self.assertAlmostEqual(dict(alt.atoms)[4], 2*dict(alt.atoms)[8])
        self.assertGreater(dict(before.atoms)[8],dict(alt.atoms)[8])
        self.assertEqual(before.loss(7,5.), alt.loss(7,5.))
        self.assertEqual(f.observe(8,5.)[0],before.loss(8,5.))
        y = (3,8)
        exact = (((20,3,4),),((35,4,5),(33,4,5),(21,8,5)))
        check = products(y,[7.,5.],exact,[EMPTY,EMPTY],[7.,5.])[1]
        self.assertAlmostEqual(check[3], before.loss(8,5.))
        self.assertAlmostEqual(check[4], alt.loss(8,5.))
