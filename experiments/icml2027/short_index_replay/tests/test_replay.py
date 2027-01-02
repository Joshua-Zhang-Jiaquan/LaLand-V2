"""Constructed integer histories only. Never open an evaluation archive."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from backoff_shared.score import postings
from backoff_state import lookup, analysis
from confirmation_training.binding import bind
from short_index import built

from short_index_replay import PINS, digest, expected, run, trace, shared


def streams():
    return {"intact":Counter(), "exchange":Counter()}


def inputs():
    prefix = (np.arange(129)%9).astype("<u4")
    observed = [(i+3)%9 if i%10 else 42 for i in range(256)]
    gates = [() if i%5 else ((56,9,4),) for i in range(256)]
    return prefix, observed, gates


class Replay(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = cls.enterClassContext(built())
        cls.collision = cls.enterClassContext(built(collisions=True))

    def test_rebuild_exact_binary(self):
        hashes = []
        for _ in range(2):
            with TemporaryDirectory() as tmp, built(parent=tmp):
                binary, = Path(tmp).glob("short-*/postings.so")
                hashes.append(digest(binary))
            self.assertFalse(binary.exists())
        self.assertEqual(*hashes)

    def test_paired_score_and_private_hooks(self):
        n, left = 129, 104
        x, observed, gates = inputs()
        donor = np.arange(left, dtype="<u4")
        args = x, donor, observed, np.linspace(3.,10.,256), gates
        reference = analysis.score(*args,cut=left)
        for library in (self.lib,self.collision):
            counts = streams()
            method = trace.packed(library,counts,n,left)
            score = bind(analysis.score,lookup=method)
            actual = score(*args,cut=left)
            for a,b in zip(actual,reference,strict=True):
                np.testing.assert_array_equal(a,b)
            for i,key in enumerate(counts):
                rows = expected(n,1,204,reference[2][2*i].tolist(),reference[2][1].tolist())
                self.assertEqual(rows,dict(counts[key]))
        self.assertIs(lookup.verified.__globals__["Index"],lookup.Index)
        self.assertIs(analysis.score.__globals__["lookup"],lookup)

    def test_no_future_and_no_missing_keys(self):
        prefix, observed, gates = inputs()
        counts = streams()
        m = trace.packed(self.lib,counts,129,104)
        first = m.verified(prefix,observed,gates,104)
        changed = m.verified(prefix,observed[:79]+[99]*177,gates,104)
        for a,b in zip(first,changed,strict=True):
            self.assertEqual(a[:80],b[:80])
        m.verified(prefix,observed,[((4,60,4),)]*256,104)
        with self.assertRaises(ValueError):
            m.verified(prefix,observed,gates,105)

    def test_wrong_order_missing_crop_or_scan(self):
        for change in ("order","crop","scan"):
            len_p = 42
            a = trace.Check(self.lib, Counter(), len_p, 21)
            try:
                a.index(np.ones(len_p,dtype="<u4"))
                with self.assertRaises(ValueError):
                    if change=="order":
                        real = a.reference.lookup()
                        a.reference.lookup = lambda: tuple(part[::-1] for part in real)
                        a.lookup()
                    else:
                        row = a.lookup()
                        if change=="crop":
                            a.scan(np.ones(len_p,dtype="<u4"))
                        else:
                            a.crop(row,21)
                        a.append(1)
            finally:
                a.close()

    def test_4k_view(self):
        ids = np.arange(4096)%257
        ids[-256:] = np.arange(256)%4 + 100
        counts = {"shared":Counter()}
        result = trace.ordinary(self.lib,counts)(ids)
        self.assertEqual(result,postings(ids))
        exact, groups = result
        votes = [sum(len(rows[j]) for rows in groups) for j in range(3)]
        self.assertEqual(dict(counts["shared"]), expected(3840,1,exact.count(()),votes))
        self.assertIs(postings.__globals__["lookup"],lookup)

    def test_reject_different_archive_or_pins(self):
        for k in PINS:
            with self.assertRaises(ValueError):
                run.run(**dict(PINS,**{k:"0"*64}))
        with self.assertRaises(ValueError):
            run.confirm("backoff_state", {}, {}, {}, {})

    def test_both_runners_rebind_only_the_intended_level(self):
        from backoff_state import run as frozen
        def capture(fn, **hooks):
            rebound = bind(fn, **hooks)
            if fn in (frozen.run, shared.frozen.run):
                return lambda: rebound  # Stop at the boundary before private recovery.
            return rebound
        large = bind(run.compute, bind=capture)(self.lib, streams())
        small = bind(shared.compute, bind=capture)(self.lib, {"shared":Counter()})
        self.assertIsNot(large.__globals__["analysis"], analysis)
        self.assertIsNot(small.__globals__["evaluate"], shared.analysis.evaluate)
        self.assertIs(frozen.run.__globals__["analysis"], analysis)
        self.assertIs(shared.frozen.run.__globals__["evaluate"], shared.analysis.evaluate)
