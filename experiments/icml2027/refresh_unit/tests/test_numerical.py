"""Run only with the project's CPU tensor dependencies and one thread."""

import json
from unittest import TestCase

import torch

from refresh_unit import measure
from refresh_unit.validate import CPU, validate


class Numerical(TestCase):
    def test_cpu_exact_rows_and_restored_projection(self):
        before = torch.get_rng_state()
        record = measure(torch.device("cpu"), 1)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(record["mode"], CPU)
        self.assertEqual(record["checks"]["compared_gradients"], 16 * 33)
        self.assertEqual(record["checks"]["counts"],
                         dict(rows=4, initial=16, backward=16, refreshes=64))
        self.assertEqual(record["paired"], [])
        self.assertEqual(validate(json.loads(json.dumps(record, allow_nan=False)), 1), record)
