"""Tiny streaming projections with independent lookups and dense candidate checks."""
from math import exp
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_greedy import Session as Prior
from adaptive_greedy.tests.test_greedy import Flat, Toy
from calibrated_cache.reference import products
from joint_reader import Session
from backoff_state import EMPTY
from backoff_state.lookup import scan
from suffix_cache.oracle import _scan


class Direct:
    """Static lookback only. The capacity check mimics the expected native interface."""

    def __init__(self,prefix):
        self.ids = prefix.tolist()
        self.capacity = len(self.ids)+256
        self.array_bytes = self.capacity*16
        self.closed = False
        self.calls = 0

    @property
    def position(self):
        return len(self.ids)

    def lookup(self):
        self.calls += 1
        return postings(self.ids)

    def append(self,y):
        self.ids.append(y)

    def close(self):
        self.closed = True


class Mirror:
    def index(self,prefix):
        self.current = Direct(prefix)
        return self.current


def postings(xs):
    ids = np.asarray(xs,dtype="<u4")
    full = _scan(ids)
    return full,EMPTY if full else scan(ids)


def run_case(test,lib,width=192,n=74):
    prompt = (np.arange(width,dtype="<u4")*3%13)
    rng = np.random.default_rng(42)
    seq = np.concatenate((prompt[:20],rng.integers(0,13,n-20)))
    hist = prompt.tolist()
    rows,groups,base,measured = [],[],[],[]
    reader = Toy()
    with Session(reader,prompt,library=lib,neural_start=width-64,targets=n) as s, \
            Prior(Toy(),prompt,neural_start=width-64,targets=n) as reference:
        for i,y in enumerate(seq):
            row,group = postings(hist)
            rows.append(row)
            groups.append(group)
            a,b = s.predict(),reference.predict()
            test.assertEqual((a.native,a.adaptive),(b.native,b.adaptive))
            test.assertEqual(a,s.predict())
            test.assertEqual(reader.calls,i+1)
            dense = np.asarray([s.scores(v) for v in range(reader.vocab)])
            np.testing.assert_allclose(np.exp(-dense).sum(0),1.,atol=3e-14,rtol=0)
            test.assertEqual(tuple(dense.argmin(0)),tuple(a))
            expected = reference.accept(int(y))
            result = s.accept(y)
            test.assertEqual(result.token,y)
            test.assertEqual(result.choices,a)
            test.assertEqual(result.position,len(hist))
            test.assertTrue(np.array_equal(dense[y],result.scores))
            test.assertEqual(result.scores.native,expected.nll.native)
            test.assertEqual(result.scores.adaptive,expected.nll.adaptive)
            test.assertLessEqual(result.candidates,45)
            test.assertEqual((result.exact,result.fallback),(bool(row),any(map(bool,group))))
            base.append(result.scores.native)
            measured.append(result.scores.calibrated)
            hist.append(int(y))
        test.assertEqual(s.remaining,0)
        test.assertEqual(s.queries,n)
        test.assertEqual(reader.seen,hist[width-64:])
        with test.assertRaises(ValueError):
            s.predict()
    test.assertTrue(any(rows))
    test.assertTrue(any(not r for r in rows))
    ref = products(seq.tolist(),base,rows,groups)
    np.testing.assert_allclose([x[0] for x in ref],measured,rtol=0,atol=1e-12)


class Check(unittest.TestCase):
    def test_shared_and_independent(self):
        lib = Mirror()
        run_case(self,lib)
        self.assertEqual(lib.current.calls,74)
        self.assertTrue(lib.current.closed)

    def test_compact_reader(self):
        # Mix random arrivals with exact repeated blocks and unrelated tokens.
        words = np.random.default_rng(944).integers(0,13,4096).tolist()
        words[-160:-120] = words[-260:-220]
        words[-120:-80] = words[-260:-220]
        for src in (words,[2]*4096):
            full,small = Toy(),Toy()
            opts = dict(library=Mirror(),neural_start=3840-64)
            with Session(full,src[:-256],**opts) as a, \
                    Session(small,src[:-256],controls=False,**opts) as b:
                with self.assertRaisesRegex(ValueError,"disabled"):
                    list(b.generate(1,rule="adaptive"))
                for j,y in enumerate(src[-256:]):
                    pred = a.predict()
                    opt = b.predict()
                    self.assertEqual((pred.native,None,pred.calibrated),opt)
                    self.assertEqual(b.predict(),opt)
                    self.assertEqual(small.calls,j+1)
                    self.assertTrue(b._tracker is b._backoff is b._odds is None)
                    for k in {y, (y+1)%13, pred.calibrated, pred.native}:
                        expected = a.scores(k)
                        self.assertEqual((expected.native,None,expected.calibrated),b.scores(k))
                    aa,bb = a.accept(y),b.accept(y)
                    self.assertEqual((aa.position,aa.exact,aa.fallback),(bb.position,bb.exact,bb.fallback))
                    self.assertEqual(aa.scores.calibrated,bb.scores.calibrated)
                    self.assertEqual(a._calibrator,b._calibrator)
                    self.assertLessEqual(bb.candidates,45)
                self.assertEqual(a.queries,b.queries)
                self.assertEqual(a.remaining,0)

    def test_selection_is_causal(self):
        ids = list(range(13))*8
        xs = ids[:96]
        def make(rule):
            with Session(Toy(),xs,library=Mirror(),targets=45) as session:
                first = session.predict()
                self.assertEqual(session.queries,1)
                generated = list(session.generate(45,rule=rule))
                self.assertEqual(first,generated[0].choices)
                self.assertEqual(session.queries,45)
                self.assertTrue(all(x.token==getattr(x.choices,rule) for x in generated))
                return first
        self.assertEqual(make("native"),make("calibrated"))
        self.assertEqual(make("adaptive"),make("calibrated"))

    def test_fail_closed_on_partial_mutation(self):
        lib = Mirror()
        reader = Toy()
        with Session(reader,[0]*32,library=lib) as s:
            s.predict()
            with patch.object(lib.current,"append",side_effect=ValueError("index failure")):
                with self.assertRaisesRegex(ValueError,"index failure"):
                    s.accept(0)
            self.assertTrue(lib.current.closed)
            with self.assertRaises(ValueError):
                s.predict()

    def test_contract_and_tie(self):
        lib = Mirror()
        with Session(Flat(),[12]*32,library=lib,targets=1) as s:
            with self.assertRaises(ValueError):
                s.scores(12)
            with self.assertRaises(ValueError):
                list(s.generate(2,rule="native"))
            self.assertEqual(tuple(s.predict()),(0,12,12))
            with self.assertRaises(ValueError):
                s.accept(-1)
            self.assertEqual(s.remaining,1)
            self.assertEqual(list(s.generate(1,rule="native"))[0].token,0)
        with self.assertRaises(ValueError):
            s.predict()
        with self.assertRaises(ValueError):
            Session(Toy(),[3]*63,library=lib)

    def test_scale_and_position_guards(self):
        lib = Mirror()
        with Session(Toy(),[4]*32,library=lib,targets=32) as s:
            s.predict()
            lib.current.ids.append(1)
            with self.assertRaises(ValueError):
                s.accept(1)


class NativeIntegration(unittest.TestCase):
    def test_both_compilers(self):
        from joint_postings import built
        for collisions in (False,True):
            with self.subTest(collisions=collisions), built(collisions=collisions) as library:
                run_case(self,library,width=3840,n=72)
                run_case(self,library,width=16128,n=72)
                source = np.tile(np.arange(13,dtype="<u4"),1500)[:16128]
                with Session(Toy(),source,library=library,neural_start=16128-64,
                             controls=False) as compact:
                    top = compact.predict()
                    light = list(compact.generate(256,rule="calibrated"))
                    self.assertIsNone(top.adaptive)
                with Session(Toy(),source,library=library,neural_start=16128-64) as s:
                    self.assertEqual(s.array_bytes,262144)
                    initial = s.predict()
                    first = s.accept(initial.calibrated)
                    self.assertTrue(first.exact)
                    self.assertEqual(first.token,initial.calibrated)
                    seq = list(s.generate(255,rule="calibrated"))
                    self.assertEqual([(x.token,x.scores.calibrated) for x in light],
                                     [(x.token,x.scores.calibrated) for x in [first,*seq]])
                    self.assertEqual(s.remaining,0)
                    self.assertEqual(s.reader.calls,256)
                    self.assertEqual(s.queries,256)
                    self.assertEqual(seq[-1].position,16383)
                    self.assertLessEqual(s.candidates,45*256)
                    with self.assertRaises(ValueError):
                        s.predict()
