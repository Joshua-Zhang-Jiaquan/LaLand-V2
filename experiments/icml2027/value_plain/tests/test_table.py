from unittest import TestCase

from pair_access.stats import summarize
from value_plain import HEADS, FIELDS, ref, decision
from value_plain.table import verify, render


class Report(TestCase):
    def test_checks(self):
        row = summarize([[[[0.] * 96] * 4] * 4] * 12, binding=True)
        row.update(near=192, median_abs_margin=0.)
        fit = dict(digest="a"*64, fitted_nll=4.)
        delta = dict(mean=0., ci95=[0., 0.], positive=0, negative=0, near=12)
        panel = dict(scores={k: row.copy() for k in HEADS},
                     minus_plain={k: delta.copy() for k in HEADS[1:]})
        report = dict(**FIELDS, geometry="a"*64, fits={k: fit.copy() for k in HEADS},
                      replica_unseen=decision(panel),
                      namespaces={n: dict.fromkeys(ref.VIEWS, panel) for n in ref.SETS})
        prior = dict(fits=dict(full=fit, null=fit), namespaces={
            n: dict.fromkeys(ref.VIEWS, dict(scores=dict(full=row, null=row))) for n in ref.SETS})
        self.assertEqual(render(verify(report, prior), "a"*64).count("| unseen |"), 14)
        for record, key, bad in [(panel["scores"]["full"], "nll", 10.),
                                 (report["replica_unseen"], "beats_null", True),
                                 (report["fits"]["null"], "digest", "c"*64),
                                 (panel["minus_plain"]["first"], "mean", .1)]:
            old = record[key]
            record[key] = bad
            with self.assertRaises(ValueError):
                verify(report, prior)
            record[key] = old
