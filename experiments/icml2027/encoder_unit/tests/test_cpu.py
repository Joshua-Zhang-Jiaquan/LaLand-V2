"""Generated eager exercises for the central CPU runner only."""

import json
import unittest

import torch

from encoder_unit import measure
from encoder_unit.exercise import _Study, _rng
from encoder_unit.validate import CPU, validate


class TestMirror(unittest.TestCase):
    def test_aba(self):
        d = torch.device("cpu")
        rng = torch.get_rng_state()
        result = measure(d, 0)
        self.assertEqual(result["mode"], CPU)
        self.assertEqual(result["shape"]["parameters"], 44704)
        self.assertEqual(result["counts"]["staged"]["continuations"], 12)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(result["checks"]["initial"], result["checks"]["final"])
        self.assertEqual(len(set(result["identity"]["targets"])), 2)
        self.assertEqual(validate(json.loads(json.dumps(result, allow_nan=False)), 0), result)

    def test_alias_state_and_target_corruption(self):
        d = torch.device("cpu")
        study = _Study(d, 0, None, _rng(d))
        order = (0, 1, 0)
        outputs = study._extract(study.paths["native"], order)
        study._verify(outputs, order)
        with self.assertRaisesRegex(ValueError, "storage"):
            study._verify([outputs[0], outputs[1], outputs[0]], order)
        with self.assertRaisesRegex(ValueError, "storage"):
            study._verify([study.refs[0], *outputs[1:]], order)
        outputs[2].view(torch.uint8)[0, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "bytes"):
            study._verify(outputs, order)
        study.rows[0].add_(0)
        with self.assertRaisesRegex(ValueError, "changed"):
            study._check()

    def test_grad_and_rank_guards(self):
        with self.assertRaises(ValueError):
            measure(torch.device("cpu"), 1)
        with torch.inference_mode(), self.assertRaises(ValueError):
            measure(torch.device("cpu"), 0)
