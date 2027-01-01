"""Cross-check the report dimensions against the full model without allocating weights."""

from dataclasses import asdict
from unittest import TestCase

import torch
import model as legacy

from generated_device.verify_result import _FIXED, _GRAD, _MOMENTS, _WEIGHTS
from generated_step.rows import LAST, SEED
from state_loop import model, recipe
from state_measure import FROZEN, PARAMS, TRAINABLE, digest


class LayoutTest(TestCase):
    def counts(self, tensors):
        items = list(tensors)
        self.assertTrue(items)
        self.assertTrue(all(t.is_meta and t.dtype == torch.float32 for t in items))
        return len(items), sum(t.numel() for t in items)

    def test_full_d2_matches_audit(self):
        cfg = recipe.Recipe(**recipe.design("D2", LAST, SEED))
        self.assertEqual(digest(asdict(cfg)), _FIXED["settings"])
        with torch.device("meta"):
            teacher = legacy.LaLaLanD(legacy.pilot(True)).float().eval().requires_grad_(False)
            student = model.make("D2", "200m")
        self.assertEqual(self.counts(teacher.parameters()), (208, FROZEN))
        self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
        self.assertEqual(self.counts(student.parameters()), (240, PARAMS))
        frozen = self.counts(p for p in student.parameters() if not p.requires_grad)
        self.assertEqual(frozen, (3, PARAMS - TRAINABLE))
        grads = self.counts(p for p in student.parameters() if p.requires_grad)
        self.assertEqual(grads, _GRAD)
        self.assertEqual(grads[1], TRAINABLE)
        self.assertEqual(_MOMENTS, (3 * grads[0], 2 * grads[1] + grads[0]))
        self.assertEqual(
            [(name, tuple(t.shape)) for name, t in student.named_buffers()],
            [("refiner.target_basis", (640, 160))],
        )
        self.assertEqual(self.counts([*student.parameters(), *student.buffers()]), _WEIGHTS)
        self.assertEqual(teacher.cfg.d_model, student.cfg.teacher_dim or student.cfg.d_model)
        self.assertEqual(teacher.cfg.text_vocab, student.cfg.text_vocab)
        self.assertEqual(teacher.cfg.mask_id, student.cfg.mask_id)
