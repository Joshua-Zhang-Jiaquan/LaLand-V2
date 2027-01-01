from unittest import TestCase

from pair_access.stats import summarize
from value_geometry import HEADS, FIELDS, PAIRS, ref
from value_geometry.table import verify, render


class TestTable(TestCase):
    def test_aggregate(self):
        logits = [0.] * 90 + [1., 1.] + [0.] * 4
        row = summarize([[[logits] * 4] * 4] * 12, binding=True)
        row.update(near=192, median_abs_margin=0.)
        fit = dict(digest="a"*64, fitted_nll=4.)
        delta = dict(mean=0., ci95=[0., 0.], positive=0, negative=0, near=12)
        diag = dict(total=1., retained=.1, survivors=384, one_each=192)
        panel = dict(scores={k: row.copy() for k in HEADS}, diagnostics=diag,
                     effects={k: delta.copy() for k in PAIRS})
        report = dict(**FIELDS, fits={k: fit.copy() for k in HEADS}, replica_unseen=False,
                      namespaces={n: dict.fromkeys(ref.VIEWS, panel) for n in ref.SETS},
                      geometry="1"*64, dictionary=11)
        prior = dict(fits=dict(squared=fit), namespaces={n: dict(panels=dict.fromkeys(
            ref.VIEWS, dict(scores=dict(squared=row)))) for n in ref.SETS})
        self.assertEqual(render(verify(report, prior), "a"*64).count("| unseen |"), 4)
        for obj, key, bad in [(report, "replica_unseen", True), (diag, "retained", 1.1),
                              (diag, "survivors", 385), (panel["scores"]["axis"], "nll", 5.)]:
            before = obj[key]
            obj[key] = bad
            with self.assertRaises(ValueError):
                verify(report, prior)
            obj[key] = before
