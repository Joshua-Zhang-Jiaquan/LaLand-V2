"""Generated inputs and an independent scalar probability oracle."""
from decimal import Decimal, localcontext
from math import exp, fsum, log
from unittest import TestCase

import numpy as np

from opening_direction import terms


def oracle(r, x, target, keep):
    """Direct uncentered softmax in higher precision, summing p log(p/q)."""
    if not keep[target]:
        return (0., 0., 0.)
    with localcontext() as ctx:
        ctx.prec = 65
        def dist(row):
            e = {j:Decimal(float(a)).exp() for j, a in enumerate(row) if keep[j]}
            total = sum(e.values())
            return {j:v/total for j,v in e.items()}
        p, q = dist(r), dist(x)
        log_ratio = {j:(q[j]/p[j]).ln() for j in p}
        kl = -sum(p[j] * t for j,t in log_ratio.items())
        shift = {j:Decimal(float(x[j]))-Decimal(float(r[j])) for j in p}
        direction = shift[target] - sum(p[j] * shift[j] for j in p)
        return float(log_ratio[target]), float(direction), float(kl)


def data():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((4, 9, 3)).astype(np.float32)
    return (*[x[:,:,k] for k in range(3)], np.array([8, 0, 5, 3], dtype=np.int64),
            np.array([1,0,0,1,0,0,1,1,1], dtype=bool))


class TestTerms(TestCase):
    def test_scalar_oracle_views_and_denominator(self):
        inputs = data()
        saved = [x.copy() for x in inputs]
        for x in inputs:
            x.flags.writeable = False
        r, a, b, y, mask = inputs
        out = terms(*inputs)
        self.assertEqual(out.shape, (4,2,2,3))
        self.assertEqual(out.dtype, np.float64)
        self.assertFalse(out.flags.writeable)
        self.assertTrue(out.flags.c_contiguous)
        for original, copy in zip(inputs,saved):
            self.assertFalse(np.shares_memory(out,original))
            np.testing.assert_array_equal(original,copy)
        with self.assertRaises(ValueError):
            out[0,0,0,0] = 0.
        expected = np.array([[[oracle(r[i], x[i], target, k)
                               for k in (np.ones_like(mask), mask)]
                              for x in (a,b)] for i,target in enumerate(y)])
        np.testing.assert_allclose(out,expected,atol=2e-14,rtol=1e-13)
        self.assertFalse(out[2,:,1].any())
        np.testing.assert_allclose(out[:,:,1].mean(0), expected[:,:,1].sum(0)/4, atol=1e-14)
        np.testing.assert_allclose(out[...,0],out[...,1]-out[...,2],atol=1e-14)
        self.assertTrue((out[...,2]>=0).all())

    def test_shifts_and_support_boundaries(self):
        r = np.array([[0.,1.,-2.],[1.,0.,4.]],dtype=np.float32)
        y = np.array([0,2])
        mask = np.ones(3,dtype=bool)
        self.assertFalse(terms(r,r+3,r-8192,y,mask).any())
        out = terms(r,-r,2*r,y,mask)
        shifted = terms(r-8192,-r+3,2*r+4,y,mask)
        np.testing.assert_array_equal(shifted,out)
        np.testing.assert_array_equal(out[:,:,0],out[:,:,1])
        mask[:2] = False
        singleton = terms(r,-r,2*r,y,mask)
        self.assertFalse(singleton[:,:,1].any())
        np.testing.assert_array_equal(out[:,:,0],singleton[:,:,0])
        mask[:] = False
        with self.assertRaises(ValueError):
            terms(r,-r,2*r,y,mask)

    def test_derivative_and_overshoot(self):
        r = np.zeros((1,3),np.float32)
        x = np.array([[1.,2.,-5.]],np.float32)
        a = terms(r,x,-x,np.array([0]),np.ones(3,bool))[0,0,0]
        def f(t):
            z = r[0].astype(float)+t*(x[0].astype(float)-r[0])
            return z[0]-log(fsum(map(exp,z)))
        h = 1e-6
        self.assertAlmostEqual(a[0], f(1)-f(0), places=14)
        self.assertAlmostEqual(a[1], (f(h)-f(-h))/(2*h), places=8)
        self.assertGreater(a[1],0.)
        self.assertLess(a[0],0.)
        self.assertGreater(f(.1),f(0))

    def test_rare_and_nearly_unchanged(self):
        r = np.array([[0.,-730.],[0.,0.]],np.float32)
        x = np.array([[-730.,0.],[0.,1e-8]],np.float32)
        y = np.array([1,0])
        out = terms(r,x,r.copy(),y,np.ones(2,bool))
        np.testing.assert_allclose(out[0,0,0], [730.,1460.,730.], atol=1e-12)
        self.assertAlmostEqual(out[1,0,0,2]/1.25e-17,1.,places=6)
        self.assertFalse(out[:,1].any())
        bad = r.copy()
        bad[0,1] = -1000.
        with self.assertRaises(ValueError):
            terms(r,x,bad,y,np.ones(2,bool))

    def test_rejections(self):
        r,x,b,y,m = data()
        def bad(i, o):
            items = [r,x,b,y,m]
            items[i] = o
            with self.assertRaises(ValueError):
                terms(*items)
        for ix in range(3):
            for val in (np.nan,np.inf,-np.inf):
                z = r.copy()
                z[-1,1] = val  # excluded from conditional vocabulary
                bad(ix,z)
        for v in (r.astype(float),r[:,:2],r[:0],r.tolist(),np.ma.array(r),
                  np.broadcast_to(r[0],r.shape)):
            bad(0,v)
        bad(1,r)
        bad(2,x[:,::-1])
        bad(3,y.astype(np.int32))
        bad(3,y[:,None])
        bad(3,y+1)
        bad(3,y-1)
        bad(4,m.astype(np.uint8))
        bad(4,m[1:])
