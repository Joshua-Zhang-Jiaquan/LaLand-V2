from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from calibrated_cache.measure import episode, observer
from calibrated_cache.schema import CONTRASTS, VIEWS, header
from calibrated_cache.stats import contrasts, summarize
from calibrated_cache.table import reconcile, render
from ordinary_backoff import LEVELS, score, wire


def generated():
    rng = np.random.default_rng(82)
    doc,other = rng.integers(0,18,(2,16384),dtype=np.uint32)
    doc[-75:] = doc[10:85]
    return doc,other,rng.uniform(.1,8.,256)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces = []
        cls.observed = observer(cls.traces)(*generated())
        study = summarize(cls.traces*240)
        cls.old = dict(arm="F2", seed=42, step=11778, terms="a"*64, checkpoint="b"*64,
                       split="development", positions=10**10, selection=False,
                       documents=240, targets=61440, pairs=120, draws=10000, units="nats per target",
                       levels={k:study["levels"][k] for k in LEVELS},support={})
        for v,item in zip(VIEWS,cls.observed[2],strict=True):
            cls.old["support"][v] = dict(exact=240*item["four"],short=240*item["short"],
                                        covered=240*item["hits"])
        cls.report = dict(header(cls.old),**study)

    def test_private_binding_preserves_all_outputs(self):
        direct = score.one(*generated())
        for x,y in zip(direct[:2],self.observed[:2],strict=True):
            self.assertEqual(x.tobytes(),y.tobytes())
        self.assertEqual(direct[2],self.observed[2])

    def test_generated_report_and_rejections(self):
        out = reconcile(self.report,self.old)
        self.assertEqual(out["decision"],dict(calibration="unresolved",
                                               address="unresolved",extra_history=False))
        self.assertFalse({"tokens","rows","inputs","records","prompts"} & set(out))
        with patch("calibrated_cache.table.parent",return_value=self.old), \
                patch("calibrated_cache.table.prior_votes",return_value=self.generated_votes()):
            self.assertIn("Calibrated 16K",render(out))
        self.assertTrue(wire(out))
        for path,bad in (("diagnostic.loss_changes",-1),("records",[]),("parent","0"*64),
                         ("views.local.audit.pair_excess",9.),
                         ("levels.intact.mean",float("nan")),
                         ("views.intact.counts.short",0),
                         ("views.exchange.cost.votes",0),
                         ("decision.extra_history",1),
                         ("contrasts.address.negative",True),
                         ("contrasts.calibration.sensitivity95",[.2,.3])):
            copy = deepcopy(out)
            *items, last = path.split(".")
            d=copy
            for item in items:
                d=d[item]
            d[last]=bad
            with self.subTest(path=path), self.assertRaises(ValueError):
                reconcile(copy,self.old)

    def generated_votes(self):
        from ordinary_backoff import SOURCES
        data = self.report
        effects = {}
        group = {d:dict(effects={}) for d in SOURCES}
        for name,key in (("local","sparse4"),("intact","sparse16")):
            v = data["views"][name]
            effects[key] = dict(length=dict(unsupported=dict(n=61440-v["cost"]["supported"])))
            q = v["contributions"]
            for d in SOURCES:
                gain = q["native_unsupported"]["by_domain"][d]-q["adaptive_unsupported"]["by_domain"][d]
                group[d]["effects"][key] = dict(length=dict(unsupported=dict(gain=gain)))
        n = data["views"]["exchange"]["cost"]["supported"]
        effects["opening"] = dict(support=dict(both=dict(n=n),control_only=dict(n=0)))
        return dict(terms=data["terms"],parent=data["parent"],pooled=dict(effects=effects),
                    by_domain=group)

    def test_reconcile_total_support_and_miss_contribution(self):
        from calibrated_cache.table import verify_votes,prior_votes
        refs = self.generated_votes()
        verify_votes(self.report,refs)
        for view in VIEWS:
            altered = deepcopy(self.report)
            altered["views"][view]["counts"]["four_covered"] -= 1
            altered["views"][view]["cost"]["supported"] -= 1
            with self.assertRaisesRegex(ValueError,"support"):
                verify_votes(altered,refs)
        altered = deepcopy(self.report)
        altered["views"]["intact"]["contributions"]["native_unsupported"]["by_domain"]["qa"] += .1
        with self.assertRaises(ValueError):
            verify_votes(altered,refs)
        frozen = prior_votes()["pooled"]["effects"]
        self.assertEqual(61440-frozen["sparse16"]["length"]["unsupported"]["n"],27130)

    def test_empty_and_mutated_futures(self):
        def evaluate(doc,base):
            arr = score.policy(doc,base)[0]
            return episode(doc,arr,*score.lists(doc),diagnostic=True)
        doc,_,base = generated()
        unique = evaluate(np.arange(4096,dtype=np.uint32),base)
        for k in ("calibrated","redistributed","constant"):
            np.testing.assert_array_equal(unique[k],base)
        full = evaluate(doc,base)
        doc[-192:] = 989
        base[-192:] = 4.
        changed = evaluate(doc,base)
        for k in ("calibrated","redistributed","constant"):
            np.testing.assert_array_equal(full[k][:64],changed[k][:64])


class Intervals(unittest.TestCase):
    def test_independent_paired_draws(self):
        rng = np.random.default_rng(81)
        x = rng.normal(size=(240,4))*[.1,.2,.1,1e-4] + [.08,.02,.05,-1e-4]
        out = contrasts(x)
        # Index each whole pair directly, never use the production count matrix.
        draw = np.random.default_rng(42)
        paired = (x[::2]+x[1::2])/2
        rep = np.zeros((10000,4))
        for k in range(4):
            indices=draw.integers(30,size=(10000,30))+30*k
            for j in range(4):
                rep[:,j] += paired[indices,j].mean(1)/4
        sd = np.std(rep,axis=0,ddof=1)
        delta = np.abs(rep-paired.mean(0))
        crit = np.quantile((delta/sd).max(1),.95)
        self.assertAlmostEqual(out["critical"],crit,delta=1e-10)
        self.assertAlmostEqual(out["radius"],np.quantile(delta.max(1),.95))
        for j,name in enumerate(CONTRASTS):
            level = out["contrasts"][name]
            self.assertAlmostEqual(level["scale"],sd[j])
            np.testing.assert_allclose(level["band95"],x[:,j].mean()+np.array([-1,1])*sd[j]*crit,
                                       atol=1e-12,rtol=0)
        self.assertEqual(out["decision"]["address"], "loss")
        self.assertEqual(out["decision"]["calibration"], "gain")
        self.assertTrue(out["contrasts"]["address"]["sensitivity95"][1]>0)

    def test_constant_strata_and_inconclusive_gate(self):
        x = np.ones((240,4))
        x[::2,0] = -1.
        x[:,1] = np.repeat([1.,2.,3.,4.],60)
        x[::2,2] += 1e-15
        x[:90,3] += .05
        out = contrasts(x)
        for name in ("calibration","history","opening"):
            self.assertEqual(out["contrasts"][name]["scale"],0.)
        self.assertEqual(out["decision"],dict(address="gain",calibration="unresolved",
                                               extra_history=False))
        self.assertEqual(out["contrasts"]["calibration"]["ties"],120)
        self.assertEqual(contrasts(np.ones((240,4)))["critical"],0.)
        with self.assertRaises(ValueError):
            contrasts(x[:239])
