from unittest import TestCase
from value_shift import HEADS, FIELDS, ref
from value_shift.table import render, verify


class Tables(TestCase):
    def test_summary(self):
        fit = dict(nll=2., binary=1.8, other=.2, correct=384, non_answer=0, rms=1., p95=1.,
                   outside=0, outside_loss=0., auc=.5, matched=.5)
        pin = "a"*64
        profile = dict(fit, correct=96, ci95=[.5, .5])
        delta = dict(mean=0., ci95=[0., 0.], positive=0, negative=0, near=12)
        panel = dict(stats={k: profile.copy() for k in HEADS}, loss_gain=delta, rank_gain=delta)
        data = dict(**FIELDS, replica_unseen="unresolved", shuffled=pin,
                    fits={k: dict(stats=fit, digest=pin, orientation=1) for k in HEADS},
                    namespaces={n: dict.fromkeys(ref.VIEWS, panel) for n in ref.SETS})
        old = dict(scores={k: dict(nll=2., correct=96) for k in HEADS})
        prior = dict(fits={k: dict(digest=pin, fitted_nll=2.) for k in HEADS},
                     namespaces={n: dict.fromkeys(ref.VIEWS, old) for n in ref.SETS})
        self.assertIn("replica unseen", render(verify(data, prior), pin))
        for key, bad in [("auc", 1.1), ("matched", .111), ("outside_loss", .6), ("binary", 2.)]:
            row = panel["stats"]["plain"]
            old = row[key]
            row[key] = bad
            with self.assertRaises(ValueError):
                verify(data, prior)
            row[key] = old
