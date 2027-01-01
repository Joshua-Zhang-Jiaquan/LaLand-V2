from unittest import TestCase

from pair_access.stats import summarize
from value_difference import DISTANCES, HEADS, FIELDS, ref
from value_difference.table import verify, render


class TestTable(TestCase):
    def test_zero_and_tampering(self):
        row = summarize([[[[0.] * 96] * 4] * 4] * 12, binding=True)
        row.update(near=192, median_abs_margin=0.)
        fit = dict(digest="a"*64, encoder="b"*64, classifier=192, fitted_nll=4.)
        zero = dict(mean=0., ci95=[0., 0.], positive=0, negative=0, near=12)
        panel = dict(scores={k: row.copy() for k in HEADS},
                     effects={k: dict(loss=zero.copy(), complete=zero.copy()) for k in DISTANCES})
        study = dict(panels=dict.fromkeys(ref.VIEWS, panel),
                     shifts=dict(midpoint_rms=0., half_gap_rms=0.))
        report = dict(**FIELDS, fits={k: fit.copy() for k in HEADS}, replica_distractor_gain=False,
                      namespaces=dict.fromkeys(ref.SETS, study))
        refpanel = dict(scores=dict(contrast=row))
        prior = dict(fits=dict(contrast=fit), namespaces={
            n: dict(panels=dict.fromkeys(ref.VIEWS, refpanel)) for n in ref.SETS})
        text = render(verify(report, prior), "d"*64)
        self.assertEqual(text.count("| distractors |"), 6)
        for data, field, bad in [(report["fits"]["absolute"], "encoder", "f"*64),
                                 (study["shifts"], "midpoint_rms", float("nan")),
                                 (panel["scores"]["product"], "nll", 2.),
                                 (panel["effects"]["squared"]["complete"], "positive", 1),
                                 (report, "replica_distractor_gain", True)]:
            old = data[field]
            data[field] = bad
            with self.assertRaises(ValueError):
                verify(report, prior)
            data[field] = old
