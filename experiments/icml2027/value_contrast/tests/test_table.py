"""Entirely generated aggregate. No captures, results or array library."""
from unittest import TestCase
from copy import deepcopy

from pair_access.stats import summarize
from value_contrast import HEADS, NEW, OLD, PLAN, TRAIN, TRANSFER, PARENT, VIEWS, original
from value_contrast.table import render, verify


def fixture():
    row = summarize([[[[0.] * 96] * 4] * 4] * 12, binding=True)
    row.update(near=192, median_abs_margin=0.)
    delta = dict(mean=0., ci95=[0., 0.], positive=0, negative=0, near=12)
    pin = "1"*64
    fits = {k: dict(digest=pin, encoder=pin if k in NEW else None,
                    classifier=192 if k in NEW else 24672, fitted_nll=4.) for k in HEADS}
    p = dict(scores={h: row.copy() for h in HEADS},
             minus_contrast={h: delta.copy() for h in HEADS[1:]})
    study = dict(panels={v: deepcopy(p) for v in original.VIEWS},
                 changes={k: delta.copy() for k in original.CHANGES})
    data = dict(version=1, plan=PLAN, training=TRAIN, transfer=TRANSFER, parent=PARENT,
                views=VIEWS, fitting_rows=768, rows=1920, seed=42, generated=True,
                training_credit=0, fits=fits, namespaces={n: deepcopy(study) for n in original.SETS},
                replica_split=dict(loss_advantage=False, majority=False, below_log_two=False))
    return data, dict(heads={h: pin for h in OLD}, namespaces=deepcopy(data["namespaces"]))


class TestReport(TestCase):
    def test_all_results(self):
        d, prior = fixture()
        text = render(verify(d, prior), "a"*64)
        self.assertEqual(text.count("| split |"), 12)
        self.assertEqual(text.count("| distractors |"), 12)
        self.assertEqual(text.count("| unseen |"), 12)

    def test_rejection(self):
        d, prior = fixture()
        split = d["namespaces"]["replica"]["panels"]["split"]
        for obj, field, val in [(split["minus_contrast"]["aligned"], "mean", .1),
                                (d["fits"]["additive"], "encoder", "0"*64),
                                (d["replica_split"], "majority", True),
                                (split["scores"]["within"], "strict", True),
                                (d, "transfer", "f"*64),
                                (d["namespaces"]["replica"]["changes"]["noise"], "positive", 13)]:
            before = obj[field]
            obj[field] = val
            with self.assertRaises(ValueError):
                verify(d, prior)
            obj[field] = before
