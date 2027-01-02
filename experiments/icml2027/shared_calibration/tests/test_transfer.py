"""Generated likelihoods only. No historical models or text inputs."""
from copy import deepcopy
from math import log
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from backoff_shared import header
from backoff_shared.analysis import evaluate, summarize
from shared_calibration import PARENT, READERS, parent, run as r, table
from shared_overlay import paired


def original(meta, tokens, native, old):
    return dict(header(old), **evaluate(meta, tokens, native, old))


def meta():
    return [dict(domain=k, nbytes=n//4 + int(i < n%4) + (2*i-3)*90)
            for k,n in paired.BYTES.items() for i in range(4)]


def memoize(fn):
    # The two generated documents repeat with identical scores and different byte weights.
    seen = {}
    def call(*args, **kwargs):
        key = tuple(v.tobytes() if isinstance(v,np.ndarray) else v for v in args[:2])
        if key not in seen:
            seen[key] = fn(*args,**kwargs)
        return seen[key]
    return call


class Transfer(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = meta()
        rng = np.random.default_rng(31)
        ids = np.tile(rng.integers(0,150,(2,4096),dtype=np.uint32),(8,1))
        ids[:,-48:] = ids[:,60:108]
        native = {k:np.tile(rng.uniform(.1,1+j,(2,256)),(8,1)) for j,k in enumerate(READERS)}
        def previous(meta, losses, errors, counts, anchor):
            return dict(readers={k:dict(levels=paired._table(v)) for k,v in
                                 r.analysis.estimates(meta,losses).items()}, work=dict(counts))
        # Capture an in-memory parent for all five synthetic streams.
        with (patch.object(r.analysis,"summarize",previous),
              patch.object(r.analysis,"score",memoize(r.analysis.score)),
              patch.object(r.analysis,"postings",memoize(r.analysis.postings))):
            old = dict(panel="generated")
            cls.old = original(cls.meta, ids, native, old)
            with patch.object(r.run,"run",original), patch.object(r,"parent",return_value=cls.old), \
                 patch.object(r,"SOURCE") as src:
                src.read_bytes.return_value = r.run.encode(cls.old).encode()
                _, _, losses, _ = r.replay(meta=cls.meta,tokens=ids,native=native,old=old)
        with patch.object(r,"episode",memoize(r.episode)):
            cls.means, cls.audits = r.measure(ids, losses, cls.old)
        cls.result = r.summarize(cls.meta, cls.means, cls.audits, cls.old)

    def test_changed_replay_bytes(self):
        def original_stub():
            return evaluate([],None,None,None)
        def evaluate_stub(meta,tokens,native,old):
            return summarize(meta,None,None,None,old)
        # bind() requires real global call sites. A trailing space changes the receipt.
        with patch.object(r,"parent",return_value=self.old), patch.object(r,"SOURCE") as src, \
             patch.object(r.run,"run",original_stub), patch.object(r.analysis,"evaluate",evaluate_stub), \
             patch.object(r.analysis,"summarize",return_value=self.old):
            src.read_bytes.return_value = r.run.encode(self.old).encode()+b" "
            with self.assertRaisesRegex(ValueError,"original shared comparison changed"):
                r.replay()


    def test_projection(self):
        d = self.result
        self.assertEqual(d["supported"], self.old["work"]["four_correct"]+self.old["work"]["covered"])
        self.assertGreater(d["supported"], 0)
        self.assertLess(d["supported"], 4096)
        self.assertIn("Qwen3.5-4B", table.render(d))
        for k in READERS:
            item = d["readers"][k]
            self.assertLess(item["audit"]["max_error"],2e-10)
            self.assertLessEqual(item["audit"]["pair_excess"],log(16)+2e-10)
            self.assertLessEqual(item["contributions"]["native_unsupported"]["mean"],0.)
        self.assertAlmostEqual(d["gap"]["mean"], d["readers"]["F2"]["levels"]["calibrated"]["mean"]
                               -d["readers"]["Qwen"]["levels"]["calibrated"]["mean"])

    def test_common_resamples(self):
        indices = np.random.default_rng(42).integers(4,size=(10000,4,4)) + 4*np.arange(4)[:,None]
        sizes = np.array([m["nbytes"] for m in self.meta])
        den = sizes[indices].sum(2)
        maxerr = np.zeros(10000)
        for k, x in self.means.items():
            effect = self.result["readers"][k]["gain"]
            values = (x[:,1]-x[:,3])*256/log(2)
            expected = (values.reshape(4,4).sum(1)/sizes.reshape(4,4).sum(1)).mean()
            draws = (values[indices].sum(2)/den).mean(1)
            maxerr = np.maximum(maxerr, np.abs(draws-expected))
            self.assertAlmostEqual(effect["mean"],expected,places=12)
            np.testing.assert_allclose(effect["ci95"],np.quantile(draws,[.025,.975]),atol=1e-12,rtol=0)
        self.assertAlmostEqual(np.quantile(maxerr,.95),self.result["radius"],places=12)

    def test_parent_digest(self):
        self.assertEqual(parent()["documents"],16)
        with patch("shared_calibration.PARENT","0"*64), self.assertRaises(ValueError):
            parent()
        with patch("shared_calibration.CACHE","0"*64), self.assertRaises(ValueError):
            parent()
        with self.assertRaises(ValueError):
            table.verify(r.SOURCE,PARENT)

    def test_corruptions(self):
        for path,value in (("readers.Qwen.levels.base.mean",1.0),
                           ("readers.H2.audit.native_excess",99.),
                           ("readers.F2.contributions.adaptive_supported.mean",0.),
                           ("readers.F1.gain.band95",[0.,0.]),("gap.mean",1.),
                           ("bytes",4096),("supported",False),
                           ("decision.all_positive", int(self.result["decision"]["all_positive"]))):
            with self.subTest(path=path), self.assertRaises(ValueError):
                table.reconcile(self.mutated(path.split("."), value), self.old)

    def mutated(self, ks, value):
        d = deepcopy(self.result)
        p = d
        for key in ks[:-1]:
            p = p[key]
        p[ks[-1]] = value
        return d

    def test_denominators_and_wrong_stream(self):
        bad = meta()
        bad[0]["nbytes"] += 1
        with self.assertRaises(ValueError):
            r.summarize(bad,self.means,self.audits,self.old)
        with self.assertRaises(ValueError):
            r.summarize(self.meta,dict(self.means,F2=self.means["F1"]),self.audits,self.old)
