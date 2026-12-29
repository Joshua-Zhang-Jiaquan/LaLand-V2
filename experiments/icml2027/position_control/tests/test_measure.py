"""Integrated support and prediction checks on entirely constructed inputs."""

from dataclasses import replace
from fractions import Fraction
import unittest

import numpy as np
import torch

from chain_pointer.reader import Prediction
from copy_calibration import fit
from position_control import counts, measure, views
from position_control.tests.test_views import sample
from signature_gate import core


def parameters(keep=True):
    reader = object.__new__(fit.mix.Frozen)
    reader.coef = torch.zeros(17, dtype=torch.float64)
    reader.coef[0] = int(keep)
    reader.reader = fit.mix.receipts.synthetic_reader()
    model = core.Model([0] * 17, [["00" * 16, 1, 1, 1]])
    return reader, model, core.Cutoff(0, Fraction(1, 2))


class Pipeline(unittest.TestCase):
    @torch.inference_mode()
    def test_population_after_predictions(self):
        shorter = np.array([80, -2, -2, -2])
        labels = [np.arange(17, 21), shorter, np.arange(20, 24), np.arange(22, 26)]
        records = [({"protected": sample()}, t, "span", not j, None) for j, t in enumerate(labels)]
        for keep in (True, False):
            study = counts.Study()
            base, n = measure.batch(fit, *parameters(keep), records, study)
            self.assertEqual((len(base), n), (4, 13))
            self.assertEqual(len(set(r.key for r in base)), 1)
            for scope, num in (("all", 4), ("two", 2 + keep), ("four", 1 + keep)):
                table = study.groups[scope]
                self.assertEqual(table["span"].totals["questions"], num)
                self.assertEqual(table["first"].totals["questions"], 1)
                self.assertEqual(table["span"].export(), table["total"].export())

    @torch.inference_mode()
    def test_invariant_violations_stop_the_batch(self):
        reader, model, gate = parameters()
        point = measure.predict(fit, reader, [sample()], model, gate)
        for field, new in (
            ("keys", [b"other"]),
            ("use", [False]),
            ("address", point.address + 1e-5),
            ("fallback", point.fallback - 1e-5),
            ("positions", point.positions + 1),
            ("valid", ~point.valid),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                measure.invariant(point, replace(point, **{field: new}), remap=False)
        with self.assertRaises(ValueError):
            measure.invariant(point, replace(point, ids=[[991] * 4]), remap=True)
        with self.assertRaises(ValueError):
            measure.invariant(point, replace(point, passed=[(True, True)]), remap=True)

    @torch.inference_mode()
    def test_identical_weights_allow_different_abstentions(self):
        # The repeated ID pools two masses above fallback. The shifted copy does not.
        query = np.arange(16)
        first = np.r_[np.arange(10), 30, 30, 31, 32, 33, 34]
        items = [(query, np.stack((first, np.arange(50, 66))), np.array([8, 6]))]
        data, starts = views.batches(items)
        self.assertEqual(starts[0, 0], 10)
        weights = torch.zeros((1, 32, 32))
        weights[0, :4, 10:16] = torch.tensor([0.31, 0.19, 0.10, 0.04, 0.01, 0.0])
        p = Prediction(weights)
        tops = [p.top(fit.mix.collect(x))[0, :4].tolist() for x in data]
        self.assertEqual(tops[0], [30] * 4)
        self.assertEqual(tops[1], [-1] * 4)
        self.assertTrue(core.complete(tops[0]))
        self.assertFalse(core.complete(tops[1]))
        self.assertEqual(tops[4], views.relabel(np.array(tops[0])).tolist())
